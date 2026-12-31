"""Run: python main.py [--seed 42] [--demand 1.0]"""
import argparse,json
from pathlib import Path
import pandas as pd
from simulation.station import load_inputs,simulate

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,default=42); parser.add_argument('--demand',type=float)
    parser.add_argument('--duration',type=float,help='arrival window, seconds')
    args=parser.parse_args()
    c,p=load_inputs()
    if args.demand is not None: c['demand_factor']=args.demand
    if args.duration is not None: c['duration_seconds']=args.duration
    rows,metrics,events=simulate(c,p,args.seed)
    out=Path(__file__).resolve().parent/'results/simulation'; out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'vehicle_table.csv',index=False)
    pd.DataFrame(events).to_csv(out/'event_log.csv',index=False)
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    (out/'run_config.json').write_text(json.dumps(dict(c,seed=args.seed),indent=2)+'\n')
    print(json.dumps(metrics,indent=2)); print('Results:',out)
if __name__=='__main__': main()
