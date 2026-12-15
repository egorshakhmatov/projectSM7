"""Calendar preservation, train-only calibration and persistent scenario effects."""
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

SCENARIOS=Path(__file__).resolve().parents[2]/'data-project'/'scenarios'
sys.path.insert(0,str(SCENARIOS))
from build_dataset import (rezone, advance_queue, calendar_digest, context_for_days, draw_accident,
                           fit_profile, generate, seasonal_context, directional_profile)


class ScenarioChecks(unittest.TestCase):
    def fixture(self):
        rng=np.random.default_rng(42)
        rows=[]
        for i in range(14*96):
            t=datetime(2024,1,1,tzinfo=timezone.utc)+timedelta(minutes=15*i)
            rows.append(dict(timestamp=t.isoformat(),is_holiday=str(int(t.day==1)),
                             is_weekend=str(int(t.weekday()>=5)),split='train' if i<10*96 else 'test',
                             **{f'delay_{d}':str(rng.uniform(.1,.8)) for d in 'ABC'}))
        return rows

    def test_calibration_never_reads_validation_or_test_values(self):
        rows=self.fixture();original=fit_profile(rows)
        changed=[{**r,**({f'delay_{d}':'99999' for d in 'ABC'} if r['split']!='train' else {})} for r in rows]
        self.assertEqual(original,fit_profile(changed))

    def test_same_seed_reproduces_values_and_preserves_every_calendar_field(self):
        rows=self.fixture();cal=json.loads((SCENARIOS/'calibration.json').read_text())
        first,report=generate(rows,cal);second,second_report=generate(rows,cal)
        self.assertEqual(first,second);self.assertEqual(report,second_report)
        self.assertEqual(calendar_digest(rows),calendar_digest(first))
        self.assertEqual(set(first[0]),set(rows[0]))
        values=np.array([[float(r[f'delay_{d}']) for d in 'ABC'] for r in first])
        self.assertTrue(np.isfinite(values).all() and (values>=0).all())
        altered=[{**r,**{f'delay_{d}':'999' for d in 'ABC'}} for r in rows]
        self.assertEqual(first,generate(altered,cal)[0])

    def test_midnight_conversion_preserves_instants_and_reassigns_flags(self):
        rows = [dict(timestamp='2024-07-06T00:15:00-05:00', is_holiday='0', is_weekend='1'),
                dict(timestamp='2024-07-06T01:00:00-05:00', is_holiday='0', is_weekend='1')]
        fixed = timezone(timedelta(hours=-6))
        result = rezone(rows, fixed)
        self.assertEqual(result[0]['timestamp'], '2024-07-05T23:15:00-06:00')
        self.assertEqual([r['is_weekend'] for r in result], ['0', '1'])
        self.assertEqual(rezone(result, fixed), result)

    def test_pems_groups_and_peak_contrasts(self):
        data = json.loads((SCENARIOS/'pems/weekly.json').read_text())
        sensors = sum(data['sensors'].values(), [])
        self.assertEqual(len(sensors), 325)
        self.assertEqual(len(set(sensors)), 325)
        profiles = np.asarray(data['excess_by_weekday_slot_direction'])
        self.assertEqual(profiles.shape, (7,96,3))
        self.assertTrue(((0 <= profiles) & (profiles <= 2)).all())
        contrast = profiles[:5,24:40].mean((0,1)) - profiles[:5,60:76].mean((0,1))
        self.assertGreater(contrast[0], contrast[2])
        self.assertGreater(contrast[2], contrast[1])

    def test_pems_changes_delays_without_redrawing_incidents(self):
        rows = self.fixture()
        cal = json.loads((SCENARIOS/'calibration.json').read_text())
        actual, report = generate(rows, cal)
        flat = json.dumps({'excess_by_weekday_slot_direction': np.zeros((7,96,3)).tolist()})
        with patch.object(Path, 'read_text', return_value=flat):
            reference, other = generate(rows, cal)
        self.assertNotEqual(actual, reference)
        self.assertEqual(calendar_digest(actual), calendar_digest(reference))
        self.assertEqual(report['accidents'], other['accidents'])
        self.assertEqual(report['weather_episodes'], other['weather_episodes'])

    def test_departure_before_thursday_holiday_and_return_at_end_of_long_weekend(self):
        days=[date(2024,7,1)+timedelta(days=i) for i in range(14)]
        c=context_for_days(days,{date(2024,7,4)},np.random.default_rng(1))
        self.assertEqual(c[date(2024,7,3)]['departure'],1.5)
        self.assertEqual(c[date(2024,7,7)]['return'],1.5)
        self.assertEqual(c[date(2024,7,12)]['departure'],1.)
        self.assertEqual(c[date(2024,7,14)]['return'],1.)

    def test_accident_queue_grows_until_clearance_and_recovers_gradually(self):
        queue=np.zeros(3);rate=np.ones(3)*.4;recovery=np.ones(3)*4;base=np.ones(3)*.3
        first=advance_queue(queue,np.array([True,False,False]),rate,recovery,base,.8)
        peak=advance_queue(first,np.array([True,False,False]),rate,recovery,base,.8)
        after=advance_queue(peak,np.zeros(3,dtype=bool),rate,recovery,base,.8)
        self.assertGreater(peak[0],first[0]);self.assertGreater(after[0],0);self.assertLess(after[0],peak[0])
        self.assertTrue(np.array_equal(peak[1:],np.zeros(2)))
        for _ in range(80):
            after=advance_queue(after,np.zeros(3,dtype=bool),rate,recovery,base,.8)
        self.assertTrue(np.array_equal(after,np.zeros(3)))

    def test_uniform_days_are_rare_and_other_days_have_real_contrast(self):
        days=[date(2024,1,1)+timedelta(days=i) for i in range(1000)]
        contexts=context_for_days(days,set(),np.random.default_rng(42))
        balanced=sum(c['balanced'] for c in contexts.values())
        self.assertGreater(balanced,0)
        self.assertLess(balanced/len(days),.04)
        for day,c in contexts.items():
            self.assertAlmostEqual(float(c['weights'].sum()),3)
            for hour in (0,8,12,18):
                weights=directional_profile(datetime.combine(day,datetime.min.time()).replace(hour=hour),False,c['weights'])
                self.assertAlmostEqual(float(weights.sum()),3)
                self.assertGreaterEqual(float(weights.max()/weights.min()),1.8-1e-10)
        # Persistent road roles remain stable across random seeds and four seasons.
        for month in (1,4,7,10):
            day=date(2024,month,15)
            while day.weekday()>=5:day+=timedelta(days=1)
            self.assertEqual(directional_profile(datetime.combine(day,datetime.min.time()).replace(hour=8)).argmax(),0)
            self.assertEqual(directional_profile(datetime.combine(day,datetime.min.time()).replace(hour=12)).argmax(),2)
            self.assertEqual(directional_profile(datetime.combine(day,datetime.min.time()).replace(hour=18)).argmax(),1)

    def test_four_seasons_have_distinct_effects_and_smooth_transitions(self):
        seasons=[seasonal_context(datetime(2024,m,16,12)) for m in (1,4,7,10)]
        for index,s in enumerate(seasons):
            self.assertAlmostEqual(float(s['weights'].sum()),1)
            self.assertGreater(s['weights'][index],.99)
        winter,spring,summer,autumn=seasons
        self.assertGreater(spring['spring_capacity_loss'],winter['spring_capacity_loss'])
        self.assertGreater(autumn['commute_gain'],summer['commute_gain'])
        self.assertGreater(autumn['twilight_penalty'],summer['twilight_penalty'])
        self.assertGreater(summer['summer_leisure'],spring['summer_leisure'])
        self.assertGreater(winter['rush_width'],summer['rush_width'])
        for month in range(1,13):
            boundary=datetime(2024,month,1)
            before=seasonal_context(boundary-timedelta(minutes=15));after=seasonal_context(boundary)
            for name in ('demand','commute_gain','spring_capacity_loss','twilight_penalty'):
                self.assertLess(abs(after[name]-before[name]),.002)

    def test_accidents_are_stochastic_reproducible_and_not_scheduled(self):
        load=np.array([1.6,.5,.9])
        def events(seed):
            rng=np.random.default_rng(seed)
            return [(i,e) for i in range(10000) if (e:=draw_accident(rng,.01,load)) is not None]
        first=events(123)
        self.assertEqual(first,events(123))
        self.assertNotEqual(first,events(456))
        self.assertTrue(40<len(first)<160)
        self.assertGreater(len(set(np.diff([i for i,_ in first]))),10)
        self.assertTrue(all(2<=e['duration']<=20 and 2<=e['recovery']<=8 for _,e in first))
        self.assertIsNone(draw_accident(np.random.default_rng(1),0,load))

    def test_load_changes_do_not_redraw_weather(self):
        rows=self.fixture();cal=json.loads((SCENARIOS/'calibration.json').read_text())
        _,original=generate(rows,cal)
        with patch('build_dataset.BALANCED_DAY_PROBABILITY',.8):
            _,altered=generate(rows,cal)
        self.assertEqual(original['weather_episodes'],altered['weather_episodes'])


if __name__=='__main__':
    unittest.main()
