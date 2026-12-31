"""Run from root: python -m analysis.prepare_stochastic_inputs"""
import json, math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from random_generator.lcg import LCG
from distributions.inverse_transform import lognormal, gamma, empirical, triangular, bernoulli

ROOT=Path(__file__).resolve().parents[1]

def main():
    out=ROOT/'results/stochastic_inputs'; out.mkdir(parents=True,exist_ok=True)
    data=pd.read_csv(ROOT/'data/processed/kagithane_clean.csv')
    fits=pd.read_csv(ROOT/'results/input_analysis/distribution_fit_results.csv')
    assert len(data)==100 and data['No'].is_unique
    assert data.loc[data.gasoline_raw==4042,'gasoline_clean'].isna().all()
    assert data.gasoline_clean.count()==99 and data.arrival.count()==99 and data.lpg.count()==100 and data.cashier.count()==100
    def params(series, model):
        row=fits[(fits.series==series)&(fits.model==model)].iloc[0]
        return json.loads(row.parameters)
    s,loc,scale=params('arrival','lognormal'); assert loc==0
    k,loc,b=params('gasoline_clean','gamma'); assert loc==0
    kc,loc,bc=params('cashier','gamma'); assert loc==0
    lpg=sorted(data.lpg.tolist())
    config={'time_unit':'seconds_assumed_from_source','arrival':{'model':'lognormal','mu':math.log(scale),'sigma':s},'gasoline':{'model':'gamma','shape':k,'scale':b,'n':99},'lpg':{'model':'empirical','sorted_values':lpg,'n':100,'assumption':'iid marginal sampling; serial dependence not preserved'},'cashier':{'model':'gamma','shape':kc,'scale':bc},'excluded_gasoline_value':4042,'arrival_initial_zero_excluded':True,'lcg':{'a':LCG.a,'c':LCG.c,'m':LCG.m,'seed':42,'uniform_mapping':'(state+0.5)/m'}}
    (ROOT/'model_parameters.json').write_text(json.dumps(config,indent=2)+'\n')
    dep=[]; fig,axs=plt.subplots(2,2,figsize=(10,6))
    for ax,name in zip(axs.flat,['arrival','gasoline_clean','lpg','cashier']):
        x=data[name].dropna().to_numpy(); z=x-x.mean(); n=len(x)
        acf=np.array([np.dot(z[:-j],z[j:])/np.dot(z,z) for j in range(1,11)])
        lags=np.arange(1,11); Q=n*(n+2)*np.cumsum(acf**2/(n-lags))
        for j,r,q in zip(lags,acf,Q): dep.append({'series':name,'n':n,'lag':j,'acf':r,'ljung_box_Q':q,'p_approx':stats.chi2.sf(q,j)})
        ax.stem(lags,acf); ax.axhline(1.96/np.sqrt(n),ls='--'); ax.axhline(-1.96/np.sqrt(n),ls='--'); ax.set(title=name,xlabel='Lag',ylabel='ACF',ylim=(-1,1))
    fig.tight_layout(); fig.savefig(out/'acf.png',dpi=150); plt.close(fig)
    pd.DataFrame(dep).to_csv(out/'dependence_analysis.csv',index=False)
    rng=LCG(42); N=10000; u=np.array([rng.random() for _ in range(N)]); ordered=np.sort(u); i=np.arange(1,N+1)
    dp=i/N-ordered; dm=ordered-(i-1)/N; D=max(dp.max(),dm.max()); critical=1.36/np.sqrt(N)
    test={'n':N,'seed':42,'D_plus':float(dp.max()),'D_minus':float(dm.max()),'D':float(D),'critical_approx':float(critical),'KS_p_reference_iid':float(stats.kstwo.sf(D,N)),'reject_at_5_percent_approx':bool(D>critical),'lag1_correlation':float(np.corrcoef(u[:-1],u[1:])[0,1]),'note':'KS is a marginal uniformity diagnostic, not proof of independence; LCG is deterministic.'}
    (out/'uniformity_test.json').write_text(json.dumps(test,indent=2)+'\n')
    pd.DataFrame({'i':i,'sorted_u':ordered,'D_plus_term':dp,'D_minus_term':dm}).to_csv(out/'ks_calculations.csv',index=False)
    states=[]; rng=LCG(42)
    for j in range(1,N+1):
        previous=rng.state; v=rng.random(); states.append((j,previous,rng.state,v))
    pd.DataFrame(states,columns=['i','previous_state','state','u']).to_csv(out/'lcg_sequence.csv',index=False)
    rng=LCG(2026); draws=[]
    for j in range(N):
        a,g,l,c=[rng.random() for _ in range(4)]
        draws.append((j+1,a,lognormal(a,config['arrival']['mu'],s),g,gamma(g,k,b),l,empirical(l,lpg),c,gamma(c,kc,bc)))
    df=pd.DataFrame(draws,columns=['i','u_arrival','arrival','u_gasoline','gasoline','u_lpg','lpg','u_cashier','cashier']); df.to_csv(out/'inverse_transform_samples.csv',index=False)
    comparison=[]
    for name,x,theory in [('arrival',data.arrival,math.exp(config['arrival']['mu']+s*s/2)),('gasoline',data.gasoline_clean,k*b),('lpg',data.lpg,np.mean(lpg)),('cashier',data.cashier,kc*bc)]:
        comparison.append({'series':name,'observed_mean':x.mean(),'model_mean':theory,'generated_mean':df[name].mean(),'generated_std':df[name].std()})
    pd.DataFrame(comparison).to_csv(out/'generated_summary.csv',index=False)
    print(json.dumps(test,indent=2)); print(pd.DataFrame(comparison).to_string(index=False)); print('Results:',out)

if __name__=='__main__': main()
