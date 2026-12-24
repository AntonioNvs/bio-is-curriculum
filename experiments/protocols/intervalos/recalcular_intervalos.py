"""Recompute harmonized pooled OOF macro-F1 and conditional paired 90% and 95% CIs.
Run: python recalcular_intervalos.py [directory containing the two original ZIPs]
Dependencies: numpy, pandas, scipy. No training/GPU required.
"""
import io,sys,zipfile,re,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
ROOT=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent
N=1000; RNG=np.random.default_rng(42)
paths=[ROOT/'SPURS_atcbench_full_20261221.zip',ROOT/'SPURS_extension_final_20261222.zip']
D={}
extra_eval={}
for path in paths:
 with zipfile.ZipFile(path) as z:
  for name in z.namelist():
   m=re.fullmatch(r'atcbench/(ohsumed|twitter|trec)/fold(\d)/(raw2|raw6|spurs)/predictions_test.csv',name)
   if not m:
    m2=re.search(r'/wos11967-5cv-[^/]+_atc_ext_(raw2|raw6|spurs)/(?:raw|is_cl)_fold(\d)/predictions_test.csv$',name)
    if not m2: continue
    ds,fold,arm='wos11967',int(m2[2]),m2[1]
   else: ds,fold,arm=m[1],int(m[2]),m[3]
   def read(n): return pd.read_csv(io.BytesIO(z.read(n)))
   pred=read(name).sort_values('idx').reset_index(drop=True)
   assert pred.idx.is_unique
   times=read(name.replace('predictions_test.csv','timings.csv')).set_index('name').seconds
   if arm == 'spurs' and ds != 'trec':
    phase = read(name.replace('predictions_test.csv','phase_metrics.csv'))
    assert len(phase)==3 and phase['pred_time_s'].notna().all()
    extra_eval[ds,fold] = float(phase['pred_time_s'].iloc[:2].sum())
   D[ds,fold,arm]=(pred,float(times['total_run_time_s']))
def f1(tp,pred,support):
 return np.divide(2*tp,pred+support,out=np.zeros_like(tp,dtype=float),where=pred+support>0).mean(axis=-1)
def score(y,p,k):
 return f1(np.bincount(y[y==p],minlength=k),np.bincount(p,minlength=k),np.bincount(y,minlength=k))
rows=[]; folds=[]
for ds in ['ohsumed','twitter','trec','wos11967']:
 arms=['raw2','spurs','raw6']; all_y=[]; all_p={a:[] for a in arms}; times={a:[] for a in arms}; groups=[]; pos=0
 for i in range(5):
  base=D[ds,i,'raw2'][0]; y=base.y_true.to_numpy(dtype=int); all_y.append(y)
  for a in arms:
   df,sec=D[ds,i,a]; assert base[['idx','y_true']].equals(df[['idx','y_true']]),(ds,i,a)
   all_p[a].append(df.y_pred.to_numpy(dtype=int));times[a].append(sec)
  for c in np.unique(y): groups.append(pos+np.flatnonzero(y==c))
  pos+=len(y)
 y=np.concatenate(all_y); p={a:np.concatenate(all_p[a]) for a in arms}; k=int(max(y.max(),*(v.max() for v in p.values())))+1
 assert np.array_equal(np.unique(y),np.arange(k)), (ds,k)
 obs={a:score(y,p[a],k) for a in arms}
 for i in range(5):
  f={a:score(all_y[i],all_p[a][i],k) for a in arms}
  folds.append(dict(dataset=ds,fold=i,n_test=len(all_y[i]),**{f'{a}_f1':f[a] for a in arms},**{f'{a}_pipeline_s':times[a][i] for a in arms}))
 # Within each fold x true-class stratum resample paired rows. Multinomial over joint prediction outcomes
 # is exactly equivalent to row bootstrap for these confusion-matrix statistics.
 counts={a:np.zeros((N,k),dtype=np.int64) for a in ['raw2','spurs']}; tps={a:np.zeros((N,k),dtype=np.int64) for a in counts}; support=np.bincount(y,minlength=k)
 for g in groups:
  c=y[g[0]]; joint,n=np.unique(p['raw2'][g]*k+p['spurs'][g],return_counts=True); w=RNG.multinomial(len(g),n/n.sum(),size=N)
  for j,code in enumerate(joint):
   for a,v in [('raw2',code//k),('spurs',code%k)]:
    counts[a][:,v]+=w[:,j]
    if v==c:tps[a][:,c]+=w[:,j]
 diff=100*(f1(tps['spurs'],counts['spurs'],support)-f1(tps['raw2'],counts['raw2'],support)); lo,hi=np.quantile(diff,[.05,.95]);
 fd=np.array([100*(r['spurs_f1']-r['raw2_f1']) for r in folds if r['dataset']==ds]); mean=fd.mean(); half=t.ppf(.975,4)*fd.std(ddof=1)/np.sqrt(5)
 row=dict(dataset=ds,set='overlap_sensitivity' if ds=='trec' else 'primary_clean',folds=5,n_test=len(y),n_classes=k,**{f'{a}_pooled_f1_pct':100*obs[a] for a in arms},delta_pp=100*(obs['spurs']-obs['raw2']),ci90_low=lo,ci90_high=hi,ci95_low=np.quantile(diff,.025),ci95_high=np.quantile(diff,.975),fold_mean_delta_pp=mean,fold_t95_low=mean-half,fold_t95_high=mean+half,**{f'{a}_pipeline_s':np.mean(times[a]) for a in arms},spurs_raw2_time_ratio=np.mean(times['spurs'])/np.mean(times['raw2']),spurs_raw6_time_ratio=np.mean(times['spurs'])/np.mean(times['raw6']))
 rows.append(row)
pd.DataFrame(rows).to_csv(Path(__file__).parent/'results_harmonized.csv',index=False,float_format='%.8f');pd.DataFrame(folds).to_csv(Path(__file__).parent/'folds_paired.csv',index=False,float_format='%.8f');print(pd.DataFrame(rows).round(4).to_string(index=False))

# Historical targets. Recalibrate on the actual hardware before training.
targets=[]
for (ds,i),extra in sorted(extra_eval.items()):
    t2,ts,t6 = [D[ds,i,a][1] for a in ('raw2','spurs','raw6')]
    target=ts-extra
    assert t2 < target < t6
    targets.append(dict(dataset=ds,fold=i,seed=42,raw2_s=t2,spurs_s=ts,
        spurs_extra_eval_s=extra,target_s=target,raw6_s=t6,
        approx_epochs_linear=2+4*(target-t2)/(t6-t2)))
assert len(targets)==15
pd.DataFrame(targets).to_csv(Path(__file__).parent/'tempos_por_fold.csv',index=False,float_format='%.6f')
