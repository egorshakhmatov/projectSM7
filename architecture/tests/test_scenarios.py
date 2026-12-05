"""Calendar preservation, train-only calibration and persistent scenario effects."""
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import sys
import unittest

import numpy as np

SCENARIOS=Path(__file__).resolve().parents[2]/'data-project'/'scenarios'
sys.path.insert(0,str(SCENARIOS))
from build_dataset import advance_queue, calendar_digest, context_for_days, fit_profile, generate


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


if __name__=='__main__':
    unittest.main()
