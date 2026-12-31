"""Paired capacity experiments with fixed CRN streams per replication."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import t
from simulation.station import load_inputs,simulate

SCENARIOS={
 'S0_reference':{},'S1_staff_minus':{'attendants':3},'S2_staff_plus':{'attendants':5},
 'S3_gasoline_minus':{'gasoline_positions':6},'S4_gasoline_plus':{'gasoline_positions':10},
 'S5_cashier_minus':{'cashiers':1},'S6_cashier_plus':{'cashiers':3},'S7_lpg_plus':{'lpg_positions':3}}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--replications',type=int,default=30); ap.add_argument('--seed',type=int,default=42); ap.add_argument('--demand',type=float,default=1.)
    a=ap.parse_args()
    if a.replications<2: ap.error('at least 2 replications required')
    c,p=load_inputs(); c['demand_factor']=a.demand
    rows=[]
    for rep in range(a.replications):
        for name,overrides in SCENARIOS.items():
            cc=dict(c,**overrides); _,m,_=simulate(cc,p,a.seed,rep)
            rows.append(dict(scenario=name,replication=rep+1,**{k:cc[k] for k in ('gasoline_positions','lpg_positions','attendants','cashiers','demand_factor')},**m))
    df=pd.DataFrame(rows)
    out=Path(__file__).resolve().parents[1]/'results/capacity'; out.mkdir(parents=True,exist_ok=True)
    df.to_csv(out/'replications.csv',index=False)
    metrics=['mean_total_wait','mean_time_in_system','throughput_per_hour','unfinished_at_cutoff','p95_total_wait','gasoline_pump_utilization','lpg_pump_utilization','attendant_utilization','cashier_utilization']
    summary=[]; paired=[]
    for name,g in df.groupby('scenario',sort=False):
        for metric in metrics:
            x=g[metric]; mu=x.mean(); half=t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
            summary.append(dict(scenario=name,metric=metric,mean=mu,ci_low=mu-half,ci_high=mu+half))
            if name!='S0_reference':
                base=df[df.scenario=='S0_reference'].set_index('replication')[metric]
                delta=g.set_index('replication')[metric]-base
                h=t.ppf(.975,len(delta)-1)*delta.std(ddof=1)/np.sqrt(len(delta))
                paired.append(dict(scenario=name,metric=metric,mean_difference=delta.mean(),ci_low=delta.mean()-h,ci_high=delta.mean()+h))
    pd.DataFrame(summary).to_csv(out/'summary.csv',index=False)
    pd.DataFrame(paired).to_csv(out/'paired_differences.csv',index=False)
    print(df.groupby('scenario',sort=False)[metrics[:4]].mean().round(2).to_string()); print('Results:',out)
if __name__=='__main__': main()
