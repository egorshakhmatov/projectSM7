"""One reproducible scenario series; calibrate on train, preserve the CSV calendar."""
from __future__ import annotations

import argparse
import calendar
import csv
import hashlib
import json
import sys
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent / "architecture"))
from forecast_contract import WINDOW,HORIZON,MIN_HISTORY,BASELINE_SPEC
DELAYS = ['delay_A', 'delay_B', 'delay_C']
FIELDS = ['timestamp', 'is_holiday', 'is_weekend', *DELAYS, 'split']
SEED = 20261205
SCENARIO_VERSION = 5
BALANCED_DAY_PROBABILITY = .02
MONTH_DEMAND = [1.05, 1.03, 1.0, 1.0, .97, .88, .82, .86, 1.02, 1.04, 1.08, 1.18]
SEASONS = ('winter', 'spring', 'summer', 'autumn')
MONTH_SEASON = np.eye(4)[[0,0,1,1,1,2,2,2,3,3,3,0]]
PROFILE_FILE = HERE/'profiles/directional_profiles.json'
DIRECTION_PROFILE = json.loads(PROFILE_FILE.read_text(encoding='utf-8'))


def seasonal_context(t):
    """Interpolate between monthly midpoints, including leap years and December."""
    fraction=(t.day-1+(t.hour+t.minute/60)/24)/calendar.monthrange(t.year,t.month)[1]
    position=t.month-1+fraction-.5
    index=int(np.floor(position));alpha=position-index
    def blend(values):
        return (1-alpha)*np.asarray(values[index%12])+alpha*np.asarray(values[(index+1)%12])
    weights=blend(MONTH_SEASON)
    return dict(weights=weights,demand=float(blend(MONTH_DEMAND)),
                commute_gain=float(weights @ np.array([1.12,1.04,.72,1.18])),
                rush_width=float(weights @ np.array([1.15,1.,.95,1.10])),
                spring_capacity_loss=float(blend([0,0,.09,.06,.02,0,0,0,0,0,0,0])),
                twilight_penalty=float(blend([.05,.05,.02,0,0,0,0,0,.01,.04,.07,.07])),
                summer_leisure=float(weights[2]))


def read(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def calendar_digest(rows):
    text = '\n'.join('|'.join(r[k] for k in ['timestamp','is_holiday','is_weekend','split']) for r in rows)
    return hashlib.sha256(text.encode()).hexdigest()


def fit_profile(rows):
    # Split selection happens before any statistic is computed.
    train = [r for r in rows if r['split'] == 'train']
    times = [datetime.fromisoformat(r['timestamp']) for r in train]
    values = np.array([[float(r[k]) for k in DELAYS] for r in train])
    profile, spread, counts = np.zeros((2,24,3)), np.zeros((2,24,3)), np.zeros((2,24),dtype=int)
    for weekend in range(2):
        for hour in range(24):
            mask = [int(t.weekday()>=5)==weekend and min((t.hour-hour)%24,(hour-t.hour)%24)<=1 for t in times]
            sample = values[mask]
            counts[weekend,hour] = len(sample)
            if len(sample):
                profile[weekend,hour] = np.median(sample,axis=0)
                q25,q75 = np.quantile(sample,[.25,.75],axis=0)
                spread[weekend,hour] = np.maximum(.025,(q75-q25)/1.349)
    base = np.array([profile[int(t.weekday()>=5),t.hour] for t in times])
    scale = np.array([spread[int(t.weekday()>=5),t.hour] for t in times])
    residual = np.clip((values-base)/np.maximum(scale,.025),-4,4)
    corr = np.corrcoef(residual.T)
    pairs = [i for i in range(1,len(times)) if times[i]-times[i-1] == timedelta(minutes=15)]
    phi = [float(np.corrcoef(residual[np.array(pairs)-1,j],residual[pairs,j])[0,1]) for j in range(3)]
    return dict(rows=len(train), median=profile.tolist(), scale=spread.tolist(), counts=counts.tolist(),
                residual_correlation=corr.tolist(), lag1=phi)


def calibrate(old_path, new_path):
    old, new = fit_profile(read(old_path)), fit_profile(read(new_path))
    # Sparse/missing Aarhus night hours retain the existing profile.
    weight = .45*np.minimum(1,np.asarray(new['counts'])/40)[...,None]
    median = (1-weight)*np.asarray(old['median'])+weight*np.asarray(new['median'])
    scale = (1-weight)*np.asarray(old['scale'])+weight*np.asarray(new['scale'])
    corr = .55*np.asarray(old['residual_correlation'])+.45*np.asarray(new['residual_correlation'])
    corr = .9*corr+.1*np.eye(3)
    phi = np.clip(.55*np.array(old['lag1'])+.45*np.array(new['lag1']),.65,.93)
    result = dict(version=1, seed=SEED, fit_scope='train only from both inputs',
                  input_sha256_lf={'previous_sm7':digest(old_path),'aarhus':digest(new_path)},
                  train_rows={'previous_sm7':old['rows'],'aarhus':new['rows']},
                  aarhus_max_weight=.45, aarhus_hour_weight=weight[:,:,0].tolist(),
                  median=median.tolist(), scale=scale.tolist(),
                  residual_correlation=corr.tolist(), lag1=phi.tolist())
    (HERE/'calibration.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return result


def pulses(day, holiday_dates):
    """Departure/return dates include adjoining weekends and travel bridge days."""
    first, last = day-timedelta(days=8), day+timedelta(days=8)
    free = {first+timedelta(days=i) for i in range((last-first).days+1)
            if (first+timedelta(days=i)).weekday() >= 5}
    for h in holiday_dates:
        free.add(h)
        # A travel assumption; existing is_holiday flags are never changed.
        if h.weekday()==1:
            free.add(h-timedelta(days=1))
        if h.weekday()==3:
            free.add(h+timedelta(days=1))
    if day not in free:
        return None
    begin=end=day
    while begin-timedelta(days=1) in free:
        begin-=timedelta(days=1)
    while end+timedelta(days=1) in free:
        end+=timedelta(days=1)
    return begin,end,any(begin<=h<=end for h in holiday_dates)


def context_for_days(days, holiday_dates, rng):
    context={}
    for day in days:
        balanced = bool(rng.random()<BALANCED_DAY_PROBABILITY)
        if balanced:
            weights=np.ones(3)
        else:
            # Small deviations around a stable road profile, no random reassignment
            # of road roles. Separate RNG streams keep weather/crashes independent.
            sigma=DIRECTION_PROFILE['daily_direction_log_std']
            weights=np.exp(rng.normal(-sigma*sigma/2,sigma,3))
            weights=weights/weights.mean()
        context[day] = {'balanced':balanced,'weights':weights,'volume':float(rng.lognormal(-.012,.12)),
                        'departure':0.,'return':0.,'holiday':day in holiday_dates}
    # Find unique non-working blocks; a Wednesday holiday is a one-day block.
    blocks=set()
    for day in days:
        block=pulses(day,holiday_dates)
        if block:
            blocks.add(block)
    for begin,end,holiday in blocks:
        strength=1.5 if holiday else 1.
        departure=begin-timedelta(days=1)
        if departure in context:
            context[departure]['departure']=strength
        if end in context:
            context[end]['return']=strength
    return context


def directional_profile(t, holiday=False, variation=None):
    """Cyclic civil-time road profiles with smooth seasonality and rare balance."""
    profile=DIRECTION_PROFILE['weekend' if holiday or t.weekday()>=5 else 'weekday']
    anchors=np.asarray(profile['weights'])
    hour=t.hour+t.minute/60
    values=np.array([np.interp(hour,profile['hours'],anchors[:,i]) for i in range(3)])
    values*=seasonal_context(t)['weights']@np.asarray(DIRECTION_PROFILE['season_direction_factors'])
    values*=np.asarray(DIRECTION_PROFILE['weekday_direction_factors'][6 if holiday else t.weekday()])
    if variation is not None:
        values*=variation
    values/=values.mean()
    # Retain the established unequal-flow constraint through profile crossings.
    ratio=DIRECTION_PROFILE['minimum_unequal_ratio']
    high,low=float(values.max()),float(values.min())
    if high/low<ratio:
        strength=(ratio-1)/((high-1)-ratio*(low-1)) if high-low>1e-8 else 0
        values=1+strength*(values-1) if strength else np.array([.9,1.5,.6])
    return values


def advance_queue(queue, blocked, rate, recovery, background, activity):
    """Accumulate while blocked, then discharge gradually after clearance."""
    growth=queue+rate*(.25+activity)*(.7+background)
    discharge=np.maximum(0,queue*np.exp(-1/recovery)-.025)
    return np.where(blocked,growth,discharge)


def draw_accident(rng, risk, load):
    """Bernoulli event per 15-minute step, not a calendar or a fixed quota."""
    if rng.random()>=risk:
        return None
    return dict(direction=int(rng.choice(3,p=load/load.sum())),
                duration=int(np.clip(np.round(rng.lognormal(np.log(5),.55)),2,20)),
                rate=float(rng.uniform(.18,.65)),recovery=float(rng.uniform(2,8)))


def generate(rows, calibration, seed=SEED):
    # Changing daily load must not redraw weather or consume the noise/event stream.
    streams=np.random.SeedSequence(seed).spawn(4)
    day_rng,weather_rng,noise_rng,accident_rng=[np.random.default_rng(s) for s in streams]
    stamps=[datetime.fromisoformat(r['timestamp']) for r in rows]
    days=sorted({t.date() for t in stamps})
    holiday_dates={t.date() for t,r in zip(stamps,rows) if r['is_holiday']=='1'}
    # Travel can start before the next New Year, beyond the final row of the file.
    for year in range(min(days).year,max(days).year+2):
        holiday_dates.add(date(year,1,1))
    context=context_for_days(days,holiday_dates,day_rng)
    profile=np.array(calibration['median']); scale=np.array(calibration['scale'])
    chol=np.linalg.cholesky(np.array(calibration['residual_correlation']))
    phi=np.array(calibration['lag1']); noise=np.zeros(3); queue=np.zeros(3)
    blocked_until=np.zeros(3,dtype=int); incident_rate=np.zeros(3); recovery=np.ones(3)*4
    load=np.ones(3); weather_until=-1; weather_start=-1; weather='dry'; strength=0.
    weather_events=[]; accidents=[]; result=[]; weather_counts=Counter()
    weekly = np.asarray(json.loads((HERE/'pems/weekly.json').read_text())['excess_by_weekday_slot_direction'])
    if weekly.shape != (7, 96, 3) or not np.isfinite(weekly).all() or np.any((weekly < 0) | (weekly > 2)):
        raise ValueError('Invalid PEMS-BAY profile')
    # Preserve the background scale of each approach on an ordinary week.
    factors = 1 + .30 * (weekly - weekly.mean(axis=(0, 1)))
    near_uniform_steps=0;season_totals=np.zeros(4)
    for i,(t,row) in enumerate(zip(stamps,rows)):
        hour=t.hour+t.minute/60; day=t.date(); info=context[day]; weekend=int(t.weekday()>=5)
        fraction=(hour%1); h=t.hour
        base=(1-fraction)*profile[weekend,h]+fraction*profile[weekend,(h+1)%24]
        width=(1-fraction)*scale[weekend,h]+fraction*scale[weekend,(h+1)%24]
        if info['balanced']:
            base=.55*base+.45*base.mean()
        target_load=np.ones(3) if info['balanced'] else directional_profile(t,info['holiday'],info['weights'])
        load=.92*load+.08*target_load
        seasonal=seasonal_context(t);season_totals+=seasonal['weights']
        daily=info['volume']; season=seasonal['demand']
        near_uniform_steps+=int(load.max()/load.min()<=1.15)
        morning=np.exp(-.5*((hour-7.8)/(1.3*seasonal['rush_width']))**2)
        evening=np.exp(-.5*((hour-17.3)/(1.8*seasonal['rush_width']))**2)
        activity=.12+.88*min(1.,np.exp(-.5*((hour-13)/5)**2))
        commute=1+.22*seasonal['commute_gain']*(morning*np.array([1.2,.7,1])+evening*np.array([.7,1.2,1]))*(not weekend)
        if info['holiday']:
            daily*=.72
        # Persistent weather episodes, including slow entry/exit. Not historical weather.
        if i>=weather_until:
            weather='dry';strength=0.
            if weather_rng.random()<.009:
                winter=t.month in (11,12,1,2,3)
                weather=str(weather_rng.choice(['rain','snow','fog'],p=[.48,.37,.15] if winter else [.85,0,.15]))
                duration=int(weather_rng.integers(8,73) if weather=='snow' else weather_rng.integers(4,49))
                weather_start=i;weather_until=i+duration;strength=float(weather_rng.uniform(.5,1))
                weather_events.append(dict(start=row['timestamp'],kind=weather,duration_minutes=duration*15))
        envelope=min(1.,(i-weather_start+1)/3,(weather_until-i)/3) if weather!='dry' else 0.
        severity=max(0.,envelope)*strength
        weather_counts[weather]+=1
        capacity_effect={'dry':0.,'rain':.22,'snow':.55,'fog':.18}[weather]*severity
        demand_reduction={'dry':0.,'rain':.04,'snow':.12,'fog':.03}[weather]*severity
        season*=1-demand_reduction
        departures=info['departure']*np.exp(-.5*((hour-17.7)/2.1)**2)
        returns=info['return']*np.exp(-.5*((hour-18.2)/2.2)**2)
        # Residential/outbound A/C and inbound B are scenario roles, not a measured road classification.
        travel_pressure=.24*departures*np.array([1.4,.65,1.1])+.28*returns*np.array([.65,1.4,1.1])
        nearest=min(abs((hday-day).days) for hday in holiday_dates)
        anticipation=max(0.,1-nearest/4)*np.exp(-.5*((hour-16)/3.2)**2)*.08
        shopping=(max(0.,(day.day-14)/17)*.13*np.exp(-.5*((hour-16)/3.4)**2)) if t.month==12 else 0.
        # Student innovations preserve heavier tails; shared covariance and AR persistence
        # keep spatial and temporal dependence rather than independent row noise.
        innovation=(noise_rng.standard_t(5,3)/np.sqrt(5/3))@chol.T
        noise=phi*noise+np.sqrt(1-phi**2)*innovation
        background=np.maximum(0,base*season*daily*load*commute+width*.50*noise)
        twilight=np.exp(-.5*((hour-7.5)/1.1)**2)+np.exp(-.5*((hour-17)/1.4)**2)
        background*= (1+seasonal['twilight_penalty']*twilight)/(1-seasonal['spring_capacity_loss'])
        leisure=.10*seasonal['summer_leisure']*weekend*np.exp(-.5*((hour-14)/2.8)**2)
        background+=leisure*load
        background=background*(1+capacity_effect)+travel_pressure+anticipation+shopping
        # Holiday traffic follows the Sunday profile. Keep the crash queue unscaled.
        slot = 4*t.hour + t.minute//15
        background *= factors[6 if info['holiday'] else t.weekday(), slot]
        risk=.0016*(.25+.75*activity)*(1+2*capacity_effect)
        event=draw_accident(accident_rng,risk,load)
        if event is not None:
            direction=event['direction'];duration=event['duration']
            blocked_until[direction]=max(blocked_until[direction],i+duration)
            incident_rate[direction]=event['rate'];recovery[direction]=event['recovery']
            accidents.append(dict(start=row['timestamp'],direction='ABC'[direction],
                                  clearance_minutes=duration*15,recovery_time_constant_minutes=round(recovery[direction]*15,2)))
        queue=advance_queue(queue,i<blocked_until,incident_rate,recovery,background,activity)
        spillover=.07*(queue.sum()-queue)
        values=np.maximum(0,background+queue+spillover)
        result.append({**row,**{key:f'{float(v):.6f}' for key,v in zip(DELAYS,values)}})
    report=dict(seed=seed,scenario_version=SCENARIO_VERSION,
                random_streams={'days':[0],'weather':[1],'noise':[2],'accidents':[3]},
                weather_model_version=1,weather_episodes=weather_events,accidents=accidents,
                weather_quarter_hours=dict(weather_counts),
                balanced_days=sum(v['balanced'] for v in context.values()),
                unequal_days=sum(not v['balanced'] for v in context.values()),
                balanced_day_probability=BALANCED_DAY_PROBABILITY,
                directional_profile_version=DIRECTION_PROFILE['version'],
                directional_profile_sha256_lf=digest(PROFILE_FILE),
                directional_profile_basis=DIRECTION_PROFILE['basis'],
                daily_direction_log_std=DIRECTION_PROFILE['daily_direction_log_std'],
                unequal_day_minimum_weight_ratio=DIRECTION_PROFILE['minimum_unequal_ratio'],
                near_uniform_flow_ratio_threshold=1.15,
                near_uniform_flow_quarter_hours=near_uniform_steps,
                near_uniform_flow_fraction=near_uniform_steps/len(rows),
                season_equivalent_quarter_hours=dict(zip(SEASONS,season_totals.tolist())),
                seasonal_transition='linear interpolation between monthly midpoints',
                departure_days=sum(v['departure']>0 for v in context.values()),
                return_days=sum(v['return']>0 for v in context.values()),
                monthly_demand_multipliers=MONTH_DEMAND,
                note='Scenario assumptions, not an archive of actual crashes or weather; not model input features.')
    return result,report


def rezone(rows, zone):
    """Preserve instants and values, assign calendar flags by destination date."""
    holidays = {datetime.fromisoformat(r['timestamp']).date() for r in rows if r['is_holiday'] == '1'}
    result = []
    for row in rows:
        t = datetime.fromisoformat(row['timestamp']).astimezone(zone)
        result.append({**row, 'timestamp': t.isoformat(), 'is_weekend': str(int(t.weekday() >= 5)),
                       'is_holiday': str(int(t.date() in holidays))})
    return result


def build(calibration, output=ROOT):
    rows=read(ROOT/'traffic_delays.csv')
    # Reconstruct the original civil-time scenario, then convert instants exactly once.
    fixed = timezone(timedelta(hours=-6))
    before = calendar_digest(rezone(rows, fixed))
    result,report=generate(rezone(rows, ZoneInfo('America/Chicago')),calibration)
    result = rezone(result, fixed)
    for event in report['weather_episodes'] + report['accidents']:
        event['start'] = datetime.fromisoformat(event['start']).astimezone(fixed).isoformat()
    assert before==calendar_digest(result)
    path=Path(output);path.mkdir(parents=True,exist_ok=True)
    with (path/'traffic_delays.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=FIELDS,lineterminator='\n');writer.writeheader();writer.writerows(result)
    counts=Counter(r['split'] for r in result)
    metadata=dict(schema_version=2,dataset_kind='unified_calibrated_scenario',rows=len(result),
                  scenario_version=SCENARIO_VERSION,builder_sha256_lf=digest(__file__),
                  directional_profile_sha256_lf=digest(PROFILE_FILE),
                  csv_sha256_lf=digest(path/'traffic_delays.csv'),calendar_sha256=before,
                  pems_profile_sha256=digest(HERE/"pems/weekly.json"),pems_weight=.30,
                  window_counts={s:n-MIN_HISTORY-HORIZON+1 for s,n in counts.items()},
                  window_specification=dict(window=WINDOW,horizon=HORIZON,min_history=MIN_HISTORY,baseline=BASELINE_SPEC),seed=SEED,
                  calibration_sha256=digest(HERE/'calibration.json'),
                  methodology='scenarios/README.md',calendar='Fixed UTC-06:00, US holiday and weekend flags by displayed date')
    (path/'provenance.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
    (HERE/'scenario_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(rows=len(result),window_counts=metadata['window_counts'],
                         accidents=len(report['accidents']),weather_episodes=len(report['weather_episodes']),
                         calendar_unchanged=True),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibrate-from',type=Path)
    parser.add_argument('--aarhus',type=Path)
    parser.add_argument('--output',type=Path,default=ROOT)
    args=parser.parse_args()
    if bool(args.calibrate_from)!=bool(args.aarhus):
        parser.error('Both --calibrate-from and --aarhus are required to recalibrate.')
    calibration=calibrate(args.calibrate_from,args.aarhus) if args.calibrate_from else json.loads((HERE/'calibration.json').read_text())
    build(calibration,args.output)
