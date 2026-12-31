"""Run from project root: python analysis/analyze_fuel_data.py --bootstrap 499"""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MODELS = {'normal':stats.norm,'exponential':stats.expon,'lognormal':stats.lognorm,'gamma':stats.gamma,'weibull':stats.weibull_min}
Q = {'normal':2,'exponential':1,'lognormal':2,'gamma':2,'weibull':2}

def fit(name,x):
    d=MODELS[name]
    return d.fit(x) if name=='normal' else d.fit(x,floc=0)

def ks(name,x,p):
    return float(stats.kstest(x, MODELS[name].cdf,args=p).statistic)

def chi(name,x,p):
    edges=MODELS[name].ppf(np.linspace(0,1,9),*p)
    edges[0],edges[-1]=-np.inf,np.inf
    obs=np.histogram(x,bins=edges)[0]; exp=len(x)/8
    terms=(obs-exp)**2/exp
    return float(terms.sum()),edges,obs,terms

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--bootstrap',type=int,default=499); args=ap.parse_args()
    if args.bootstrap<1: ap.error('--bootstrap must be positive')
    root=Path(__file__).resolve().parent.parent
    out=root/'results'/'input_analysis'; out.mkdir(parents=True,exist_ok=True)
    raw=pd.read_excel(root/'data/raw/kagithane_fuel_station.xlsx',sheet_name='Sayfa1')
    obs=raw.loc[raw['No'].notna()].copy(); summary=raw.loc[raw['No'].isna()]
    print('Excluded unnumbered rows:\n',summary.to_string(index=False))
    assert len(obs)==100 and obs['No'].is_unique
    cols={'arrival':'Interarrival time','lpg':'Service Time (gas)','gasoline_raw':'Service Time (benzin)','cashier':'Service Time( cashier)'}
    clean=pd.DataFrame({k:pd.to_numeric(obs[v],errors='raise') for k,v in cols.items()})
    clean.insert(0,'No',obs['No']); assert clean.notna().all().all()
    assert clean['arrival'].iloc[0]==0 and (clean['arrival'].iloc[1:]>0).all()
    assert (clean[['lpg','gasoline_raw','cashier']]>0).all().all()
    clean.loc[clean.index[0],'arrival']=np.nan
    clean['gasoline_clean']=clean['gasoline_raw'].mask(clean['gasoline_raw']==4042)
    assert clean['gasoline_clean'].isna().sum()==1
    processed=root/'data'/'processed'; processed.mkdir(parents=True,exist_ok=True)
    clean.to_csv(processed/'kagithane_clean.csv',index=False)
    rows=[]; detail=[]; desc=[]; rng=np.random.default_rng(20261230)
    for key in ['arrival','gasoline_raw','gasoline_clean','lpg','cashier']:
        x=clean[key].dropna().to_numpy(); n=len(x); q1,q3=np.quantile(x,[.25,.75]); iqr=q3-q1
        desc.append({'series':key,'n':n,'mean':x.mean(),'std':x.std(ddof=1),'min':x.min(),'q1':q1,'median':np.median(x),'q3':q3,'max':x.max(),'skew':stats.skew(x,bias=False),'lag1_correlation':pd.Series(x).autocorr(),'iqr_outliers':int(((x<q1-1.5*iqr)|(x>q3+1.5*iqr)).sum())})
        local=[]
        for name,d in MODELS.items():
            p=fit(name,x); ll=float(d.logpdf(x,*p).sum()); D=ks(name,x,p); X,edges,counts,terms=chi(name,x,p); df=7-Q[name]
            exceed=0
            for _ in range(args.bootstrap):
                y=d.rvs(*p,size=n,random_state=rng); yp=fit(name,y); exceed+=ks(name,y,yp)>=D
            r={'series':key,'model':name,'n':n,'AIC':2*Q[name]-2*ll,'KS_D':D,'KS_bootstrap_p':(exceed+1)/(args.bootstrap+1),'chi_square':X,'df':df,'chi_p_approx':stats.chi2.sf(X,df),'parameters':json.dumps([float(v) for v in p])}
            local.append(r); rows.append(r)
            for j in range(8): detail.append({'series':key,'model':name,'bin':j+1,'lower':edges[j],'upper':edges[j+1],'observed':counts[j],'expected':n/8,'contribution':terms[j]})
        best=min(local,key=lambda r:r['AIC']); print(key, 'n=',n,'mean=',round(x.mean(),4),'lowest AIC:',best['model'],flush=True)
        fig,ax=plt.subplots(figsize=(8,5)); ax.hist(x,bins='fd' if key!='gasoline_raw' else 30,density=True,alpha=.45,label='Observations'); grid=np.linspace(0,x.max()*1.05,1000)
        for r in local:
            d=MODELS[r['model']]; ax.plot(grid,d.pdf(grid,*json.loads(r['parameters'])),label=r['model'])
        ax.set(xlabel='Time (seconds; assumed source unit)',ylabel='Density',title=key); ax.legend(); fig.tight_layout(); fig.savefig(out/f'{key}_histogram.png',dpi=150); plt.close(fig)
        fig,axs=plt.subplots(2,3,figsize=(12,7)); probs=(np.arange(n)+.5)/n
        for ax,r in zip(axs.flat,local):
            theoretical=MODELS[r['model']].ppf(probs,*json.loads(r['parameters'])); ax.scatter(theoretical,np.sort(x),s=9); lo=min(theoretical.min(),x.min()); hi=max(theoretical.max(),x.max()); ax.plot([lo,hi],[lo,hi],'k--',lw=1); ax.set_title(r['model']); ax.set_xlabel('Theoretical'); ax.set_ylabel('Observed')
        axs.flat[-1].axis('off'); fig.suptitle(key); fig.tight_layout(); fig.savefig(out/f'{key}_qq.png',dpi=150); plt.close(fig)
    fits=pd.DataFrame(rows).sort_values(['series','AIC']); descriptive=pd.DataFrame(desc); bins=pd.DataFrame(detail)
    fits.to_csv(out/'distribution_fit_results.csv',index=False); descriptive.to_csv(out/'descriptive_statistics.csv',index=False); bins.to_csv(out/'chi_square_calculations.csv',index=False)
    with pd.ExcelWriter(out/'input_analysis.xlsx',engine='openpyxl') as w:
        descriptive.to_excel(w,sheet_name='Statistics',index=False); fits.to_excel(w,sheet_name='Distribution fits',index=False); bins.to_excel(w,sheet_name='Chi square bins',index=False); clean.to_excel(w,sheet_name='Clean observations',index=False); summary.to_excel(w,sheet_name='Excluded summary',index=False)
    print('\n',fits.drop(columns='parameters').round(5).to_string(index=False)); print('\nResults:',out)
    print('Note: chi-square p values are approximate; bootstrap KS refits each replicate. No final distribution is automatically selected.')

if __name__=='__main__': main()
