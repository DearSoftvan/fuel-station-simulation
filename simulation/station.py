"""Finite-horizon discrete-event model. Time unit: seconds.
FIFO independent pools; pump remains seized until departure.
Inputs are pre-generated in fixed draw order for common random numbers.
"""
from dataclasses import dataclass, asdict
from collections import deque
import heapq
import itertools
import math
import json
from pathlib import Path
from statistics import mean
from random_generator.lcg import LCG
from distributions.inverse_transform import lognormal, gamma, empirical, triangular
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STRIDE = 1_000_000
DRAWS_PER_VEHICLE = 11

def load_inputs():
    return (json.loads((ROOT/'station_config.json').read_text()),
            json.loads((ROOT/'model_parameters.json').read_text()))

def validate_config(c):
    for k in ('gasoline_positions','lpg_positions','attendants','cashiers'):
        if type(c[k]) is not int or c[k] < 1: raise ValueError(k+' must be positive integer')
    for k in ('lpg_probability','cashier_probability'):
        if not 0 <= c[k] <= 1: raise ValueError(k+' must be in [0,1]')
    for k in ('duration_seconds','demand_factor'):
        if not math.isfinite(c[k]) or c[k]<=0: raise ValueError(k+' must be positive')
    for k in ('setup','finish','pos','cashier_walk','departure'):
        a,b,d=c[k+'_triangular_seconds']
        if not all(math.isfinite(x) for x in (a,b,d)) or not 0<=a<=b<=d or a==d:
            raise ValueError(k+' invalid triangular parameters')

def replication_seed(seed, replication):
    """Jump ahead using affine composition modulo m; nonoverlapping
    segments of STRIDE draws for up to floor(m/STRIDE) replications."""
    if not 0 <= replication < LCG.m//STRIDE: raise ValueError('replication out of range')
    n=replication*STRIDE
    a,b=LCG.a,LCG.c
    A,B=1,0
    while n:
        if n&1: A,B=(a*A)%LCG.m,(a*B+b)%LCG.m
        a,b=(a*a)%LCG.m,(a*b+b)%LCG.m
        n>>=1
    return (A*seed+B)%LCG.m

@dataclass(frozen=True)
class Vehicle:
    id: int
    arrival: float
    fuel: str
    payment: str
    fuel_service: float
    setup: float
    flow: float
    finish: float
    payment_service: float
    walk: float
    departure: float

def generate_vehicles(c, p, seed=42, replication=0):
    """Sample all potential durations even when their branch is unused."""
    validate_config(c)
    rng=LCG(replication_seed(seed,replication))
    t=0.; vehicles=[]
    for i in range(1,STRIDE//DRAWS_PER_VEHICLE+1):
        u=[rng.random() for _ in range(DRAWS_PER_VEHICLE)]
        t+=lognormal(u[0],p['arrival']['mu'],p['arrival']['sigma'])/c['demand_factor']
        if t>c['duration_seconds']: return vehicles
        fuel='lpg' if u[1]<c['lpg_probability'] else 'gasoline'
        payment='cashier' if u[2]<c['cashier_probability'] else 'pos'
        g=gamma(u[3],p['gasoline']['shape'],p['gasoline']['scale'])
        l=empirical(u[4],p['lpg']['sorted_values'])
        total=l if fuel=='lpg' else g
        cashier=gamma(u[5],p['cashier']['shape'],p['cashier']['scale'])
        start=triangular(u[6],*c['setup_triangular_seconds'])
        end=triangular(u[7],*c['finish_triangular_seconds'])
        # Split total recorded service, not add setup/finish to it.
        # If exceptionally short, reserve at least 10% for fuel flow.
        if start+end>0.9*total:
            ratio=0.9*total/(start+end); start*=ratio; end*=ratio
        pos=triangular(u[8],*c['pos_triangular_seconds'])
        walk=triangular(u[9],*c['cashier_walk_triangular_seconds']) if payment=='cashier' else 0.
        depart=triangular(u[10],*c['departure_triangular_seconds'])
        vehicles.append(Vehicle(i,t,fuel,payment,total,start,total-start-end,end,
                                cashier if payment=='cashier' else pos,walk,depart))
    raise RuntimeError('replication exceeded assigned LCG segment')

class Engine:
    def __init__(self,horizon):
        self.now=0.; self.horizon=horizon; self.events=[]; self.counter=itertools.count(); self.log=[]
    def after(self,delay,callback,*args):
        if delay<0: raise ValueError('negative delay')
        heapq.heappush(self.events,(self.now+delay,next(self.counter),callback,args))
    def run(self):
        while self.events:
            self.now,_,cb,args=heapq.heappop(self.events); cb(*args)
    def record(self,vid,event,resource=''):
        self.log.append({'time_seconds':self.now,'vehicle_id':vid,'event':event,'resource':resource})

class Pool:
    """FIFO resource with clipped time integrals in [0,horizon]."""
    def __init__(self,env,name,capacity):
        self.env=env; self.name=name; self.capacity=capacity; self.busy=set(); self.queue=deque()
        self.last=0.; self.area_busy=0.; self.area_queue=0.; self.max_queue=0
    def tally(self):
        now=min(self.env.now,self.env.horizon)
        dt=now-self.last; self.area_busy+=dt*len(self.busy); self.area_queue+=dt*len(self.queue); self.last=now
    def request(self,vid,cb):
        self.tally(); self.env.record(vid,'request',self.name)
        if len(self.busy)<self.capacity:
            self.grant(vid,cb)
        else:
            self.queue.append((vid,cb))
            if self.env.now<=self.env.horizon: self.max_queue=max(self.max_queue,len(self.queue))
    def grant(self,vid,cb):
        assert vid not in self.busy and len(self.busy)<self.capacity
        self.busy.add(vid); self.env.record(vid,'seize',self.name)
        self.env.after(0,cb)
    def release(self,vid):
        self.tally(); self.busy.remove(vid); self.env.record(vid,'release',self.name)
        if self.queue:
            v,cb=self.queue.popleft(); self.grant(v,cb)
    def metrics(self):
        # run drains the system; no active jobs remain, so remaining area is zero
        self.tally()
        return {'utilization':self.area_busy/(self.capacity*self.env.horizon),
                'mean_queue':self.area_queue/self.env.horizon,'max_queue':self.max_queue}

class Station:
    def __init__(self,c):
        validate_config(c); self.c=c; self.env=Engine(c['duration_seconds']); e=self.env
        self.pools={name:Pool(e,name,c[key]) for name,key in [
            ('gasoline_pump','gasoline_positions'),('lpg_pump','lpg_positions'),
            ('attendant','attendants'),('cashier','cashiers')]}
        self.rows={}
    def arrive(self,v):
        e=self.env; row=asdict(v); self.rows[v.id]=row
        e.record(v.id,'arrival'); pool=self.pools[v.fuel+'_pump']; staff=self.pools['attendant']; cashier=self.pools['cashier']
        def mark(key): row[key]=e.now
        def get_pump():
            mark('pump_entry'); mark('setup_request'); staff.request(v.id,start_setup)
        def start_setup():
            mark('setup_start'); e.after(v.setup,setup_done)
        def setup_done():
            mark('flow_start')
            if v.fuel=='gasoline': staff.release(v.id)
            e.after(v.flow,flow_done)
        def flow_done():
            mark('flow_end'); mark('finish_request')
            if v.fuel=='lpg': start_finish()
            else: staff.request(v.id,start_finish)
        def start_finish():
            mark('finish_start'); e.after(v.finish,finish_done)
        def finish_done():
            mark('finish_end'); staff.release(v.id)
            e.after(v.walk/2,request_payment)
        def request_payment():
            mark('payment_request')
            (cashier if v.payment=='cashier' else staff).request(v.id,start_payment)
        def start_payment():
            mark('payment_start'); e.after(v.payment_service,payment_done)
        def payment_done():
            mark('payment_end')
            (cashier if v.payment=='cashier' else staff).release(v.id)
            e.after(v.walk/2+v.departure,leave)
        def leave():
            mark('exit'); pool.release(v.id); e.record(v.id,'exit')
        pool.request(v.id,get_pump)
    def run(self, vehicles):
        for v in vehicles: self.env.after(v.arrival,self.arrive,v)
        self.env.run()
        # Ensure the integrals cover the complete window even for an empty run.
        self.env.now=max(self.env.now,self.env.horizon)
        rows=[self.rows[k] for k in sorted(self.rows)]
        for r in rows:
            r['pump_wait']=r['pump_entry']-r['arrival']
            r['setup_wait']=r['setup_start']-r['setup_request']
            r['finish_wait']=r['finish_start']-r['finish_request']
            r['payment_wait']=r['payment_start']-r['payment_request']
            r['attendant_wait']=r['setup_wait']+r['finish_wait']+(r['payment_wait'] if r['payment']=='pos' else 0)
            r['cashier_wait']=r['payment_wait'] if r['payment']=='cashier' else 0.
            r['total_wait']=sum(r[k] for k in ('pump_wait','setup_wait','finish_wait','payment_wait'))
            r['pump_occupancy']=r['exit']-r['pump_entry']; r['time_in_system']=r['exit']-r['arrival']
            r['completed_in_window']=r['exit']<=self.env.horizon
        assert all(not p.busy and not p.queue for p in self.pools.values())
        n=len(rows); H=self.env.horizon; done=sum(r['completed_in_window'] for r in rows)
        metrics={'arrived':n,'completed_in_window':done,'unfinished_at_cutoff':n-done,
                 'completed_after_drain':n,'throughput_per_hour':done*3600/H,
                 'drain_seconds':max(0.,max((r['exit'] for r in rows),default=0.)-H)}
        for k in ('pump_wait','setup_wait','finish_wait','payment_wait','attendant_wait','cashier_wait','total_wait','time_in_system','pump_occupancy'):
            metrics['mean_'+k]=mean(r[k] for r in rows) if rows else 0.
        metrics['p95_total_wait']=float(np.quantile([r['total_wait'] for r in rows],.95)) if rows else 0.
        paying=[r['cashier_wait'] for r in rows if r['payment']=='cashier']
        metrics['mean_cashier_wait_conditional']=mean(paying) if paying else 0.
        for name,p in self.pools.items():
            metrics.update({name+'_'+k:v for k,v in p.metrics().items()})
        return rows,metrics,self.env.log

def simulate(c,p,seed=42,replication=0):
    return Station(c).run(generate_vehicles(c,p,seed,replication))
