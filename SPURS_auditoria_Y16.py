#!/usr/bin/env python3
"""Auditoria de Books e Reuters-90, pacote Y13-Y16. Python 3.10+, numpy, pandas.

Na pasta que contém data/runs_index.csv e data/bootstrap.csv:
    python3 SPURS_auditoria_Y16.py > agregados.json
Com acesso às predições na raiz que contém runpod_results/:
    python3 SPURS_auditoria_Y16.py --root /caminho/da/raiz > auditoria.json

A opção --data permite indicar a pasta data separadamente. O programa só lê
arquivos. A segunda chamada exige predictions_test.csv para os braços principais
(SPURS, Raw@2 e Raw-budget). Não requer o arquivo de grupos da rodada Y12.
Os grupos de Reuters seguem a reconstrução Y12 pelo suporte registrado pelo
seletor em Y1/IS. Conferir contra os IDs originais e a definição final do artigo.
O script não comprova o modelo efetivamente carregado, o uso de cópias no treino
ou a separação entre treino/validação/teste. Para isso, são necessários os logs
de execução e os IDs de origem de cada partição e fase.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd

ENC = ('ModernBERT','RoBERTa')
DATASETS = {'books': (8, (42,)), 'reuters90': (90, (42,1042,2042))}
NBOOT = 10_000


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def get_rows(index, ds, camp, arm):
    a = index[(index.dataset==ds) & (index.campaign==camp) &
              (index.arm==arm)].sort_values('fold').reset_index(drop=True)
    require(list(a.fold) == list(range(5)), f'Folds incorretos: {ds}/{camp}/{arm}')
    return a


def retained(row):
    total = json.loads(row.total_by_class)
    removed = json.loads(row.removed_by_class)
    rem = {k:v-removed.get(k,0) for k,v in total.items()}
    require(sum(total.values()) == row.n_train_before and sum(rem.values()) == row.n_train_after
            and min(rem.values()) >= 0, f'Contagens inconsistentes em {row.dir}')
    return total, rem


def audit_counts(index, root):
    d = index[index.dataset=='reuters90']
    raw = get_rows(d, 'reuters90','Y1','raw')
    is_only = d[((d.campaign=='Y1') & (d.arm=='is')) | (d.campaign=='Y5')]
    checks = []
    for x in is_only.itertuples():
        total,rem = retained(x)
        checks.append(dict(campaign=x.campaign, arm=x.arm, fold=x.fold,
            pre_minus_raw=int(x.n_train_before-raw.n_train.iloc[x.fold]),
            pre_min=min(total.values()), post_min=min(rem.values()),
            post_below_5=sum(v<5 for v in rem.values()),
            deficit=sum(max(0,5-v) for v in rem.values()),
            training_excess=int(x.n_train-x.n_train_after)))
    reps = index[index.campaign.isin(['Y15','Y16'])]
    pairs,flags = [],Counter()
    for r in reps.itertuples():
        a = index[(index.dataset==r.dataset) & (index.fold==r.fold) &
                  (index.arm==r.arm.replace('_min5',''))]
        require(len(a)==1, f'Sem par único para {r.arm} no fold {r.fold}')
        ref = a.iloc[0]
        diffs = [k for k in ('n_train','max_steps','visits','tokens','avg_seq_len')
                 if not np.isclose(ref[k],getattr(r,k),rtol=0,atol=1e-8)]
        pairs.append(dict(dataset=r.dataset,arm=r.arm,fold=r.fold,
                          fields_different=diffs,f1_difference=float(r.f1_final-ref.f1_final)))
        if root:
            cfg = safe_path(root,r.dir,'config.json')
            v = json.loads(cfg.read_text(encoding='utf-8-sig')).get('raw_upsample_min_count','absent') if cfg.is_file() else 'file_missing'
            flags[str(v)] += 1
    rb = index[index.hf_model=='roberta-base']
    return dict(is_only=checks, n_is_agreements=sum(x['training_excess']==x['deficit'] for x in checks),
        n_is_positive_deficits=sum(x['deficit']>0 for x in checks),
        repeat_pairs=pairs,n_equal_exposure=sum(not p['fields_different'] for p in pairs),
        n_repeat_rows_with_class_support=int(reps.total_by_class.notna().sum()),
        raw_upsample_min_count_Y15_Y16=dict(flags) if root else 'not_checked',
        roberta_model_field={str(k):int(v) for k,v in rb.model.value_counts().items()})


def specs(index, b, ds):
    k,seeds=DATASETS[ds]
    arms, expected, stats = {},{},{}
    for row in b[b.dataset==ds].itertuples():
        if not row.comparison.startswith('SPURS-') or not row.arm_b.endswith(('raw_budget','raw_ep2')):
            continue
        a = get_rows(index,ds,row.campaign_a,row.arm_a)
        c = get_rows(index,ds,row.campaign_b,row.arm_b)
        enc = ENC[int('rb_' in row.arm_b)]
        seed = int(a.train_seed.fillna(42).iloc[0])
        role = 'budget' if row.arm_b.endswith('raw_budget') else 'raw2'
        name = f'{seed}/{enc}/{role}'
        require(name not in stats and row.n_classes==k and row.n_folds==5, name)
        require(abs(row.f1_a-row.f1_b-row.delta_hat)<1e-8, name+' delta')
        for label,t,val in [('spurs',a,row.f1_a),(role,c,row.f1_b)]:
            key=(seed,enc,label)
            require((t.train_seed.fillna(t.random_state)==seed).all(), name+' seed')
            require((t.hf_model==('roberta-base' if enc==ENC[1] else 'answerdotai/ModernBERT-base')).all(), name+' hf_model')
            if key in arms:
                require(t.dir.equals(arms[key].dir) and abs(expected[key]-val)<1e-8, name+' SPURS inconsistente')
            arms[key],expected[key]=t,val
        ts,tc = a.total_run_time_s.mean(),c.total_run_time_s.mean()
        stats[name]=dict(delta=row.delta_hat, ci90_from_csv=[row.ci_low,row.ci_high],
              inside_margin=bool(row.ci_low>=-0.01 and row.ci_high<=0.01),
              foldmean_delta=float((a.f1_final-c.f1_final).mean()),
              spurs_folds_ahead=int((a.f1_final>c.f1_final).sum()),
              seconds_spurs=float(ts),seconds_control=float(tc),
              control_time_change_pct=float(100*(tc/ts-1)),
              control_folds_faster=int((c.total_run_time_s<a.total_run_time_s).sum()),
              n=row.n_instances)
    require(set(arms)=={(s,e,r) for s in seeds for e in ENC for r in ('spurs','raw2','budget')},
            f'Braços incompletos em {ds}')
    return arms,expected,stats


def safe_path(root,folder,name):
    p=(root/folder/name).resolve()
    require(root in p.parents,'Caminho fora da raiz')
    return p


def f1(code, k, ids):
    # Um conjunto de classes fixo para cada reamostragem. 0/0 recebe zero.
    m = len(ids)
    joint = code[ids] + (np.arange(m,dtype=np.int32)*k*k)[:,None]
    cm = np.bincount(joint.ravel(),minlength=m*k*k).reshape(m,k,k)
    den=cm.sum(1)+cm.sum(2)
    return np.divide(2*np.diagonal(cm,axis1=1,axis2=2),den,
                     out=np.zeros((m,k),float),where=den>0)


def predictions(root,ds,arms,expected,n):
    k=DATASETS[ds][0]
    ref,frames={},{}
    for key,rows in arms.items():
        frames[key]=[]
        for r in rows.itertuples():
            p=safe_path(root,r.dir,'predictions_test.csv')
            df=pd.read_csv(p,usecols=['idx','y_true','y_pred'],encoding='utf-8-sig')
            require(not df.isna().any().any() and df.idx.is_unique,f'ID duplicado ou dado ausente em {p}')
            df=df.sort_values('idx').reset_index(drop=True)
            pair=df[['idx','y_true']]
            require(ref.setdefault(r.fold,pair).equals(pair),f'Divergência de IDs/rótulos em {ds}, fold {r.fold}, {key}')
            frames[key].append(df)
    truth=pd.concat([ref[j] for j in range(5)],ignore_index=True)
    labels=np.unique(truth.y_true)
    require(len(truth)==n and len(labels)==k, f'N ou classes incompatíveis em {ds}')
    codes, foldinfo = {}, []
    for key,lst in frames.items():
        chunks=[]
        for fold,df in enumerate(lst):
            require(df.y_pred.isin(labels).all(),f'Predição fora das classes em {key}')
            a=np.searchsorted(labels,df.y_true)
            p=np.searchsorted(labels,df.y_pred)
            code=(a*k+p).astype(np.int32)
            chunks.append(code)
            scores=f1(code,k,np.arange(len(code))[None,:])[0]
            active=np.union1d(a,p)
            native=float(scores[active].mean())
            require(abs(native-arms[key].f1_final.iloc[fold])<1e-7, f'F1 por fold não confere em {key}, fold {fold}')
            foldinfo.append(dict(seed=key[0],encoder=key[1],arm=key[2],fold=fold,
                n_true_classes=len(np.unique(a)),n_true_or_pred_classes=len(active),
                f1_dynamic=native,f1_fixed=float(scores.mean())))
        codes[key]=np.concatenate(chunks)
        point=f1(codes[key],k,np.arange(n)[None,:])[0].mean()
        require(abs(point-expected[key])<1e-7,f'F1 agrupado não confere em {ds}/{key}')
    return codes,labels,dict(fold_metrics=foldinfo,
        idx_repeated_across_test_folds=int(truth.idx.duplicated().sum()),
        note='Conferir se idx é global ou local ao fold. O pareamento usa (fold,idx,y_true).')


def group_columns(index,labels):
    scores=Counter()
    for x in get_rows(index,'reuters90','Y1','is').itertuples():
        scores.update({int(k):v for k,v in json.loads(x.total_by_class).items()})
    order=sorted(scores,key=lambda i:(scores[i],i))
    require(set(order)==set(labels),'IDs de classe no seletor e no teste não coincidem')
    return np.searchsorted(labels,order).reshape(3,30)


def contrasts(d,ds,groups):
    out={}
    for seed in DATASETS[ds][1]:
        for e in ENC:
            s,r,b=[d[seed,e,x] for x in ('spurs','raw2','budget')]
            for tag,z in [('budget',s-b),('raw2',s-r),('gain_full',b-r)]:
                prefix=f'{seed}/{e}/{tag}/'
                out[prefix+'macro']=z.mean(1)
                if groups is not None and tag=='budget':
                    g=z[:,groups].mean(2)
                    for j,label in enumerate(['rare','mid','frequent']):
                        out[prefix+label]=g[:,j]
                    out[prefix+'rare_minus_mid']=g[:,0]-g[:,1]
        for tag in ['budget/macro','raw2/macro','gain_full/macro']+(['budget/rare','budget/rare_minus_mid'] if groups is not None else []):
            out[f'{seed}/RoBERTa_minus_ModernBERT/{tag}']=out[f'{seed}/{ENC[1]}/{tag}']-out[f'{seed}/{ENC[0]}/{tag}']
    return out


def bootstrap(codes,k,ds,groups,repeats=NBOOT):
    n=len(next(iter(codes.values())))
    def calc(ix):
        return contrasts({key:f1(code,k,ix) for key,code in codes.items()},ds,groups)
    point=calc(np.arange(n)[None,:])
    resamples={key:np.empty(repeats) for key in point}
    rng=np.random.default_rng(42)
    for i in range(0,repeats,64):
        b=min(repeats-i,64)
        for key,x in calc(rng.integers(0,n,size=(b,n),dtype=np.int64)).items():
            resamples[key][i:i+b]=x
    return {key:dict(delta=float(x[0]),ci90=np.percentile(resamples[key],[5,95]).tolist())
            for key,x in point.items()}


def run(data,root=None):
    d=pd.read_csv(data/'runs_index.csv')
    b=pd.read_csv(data/'bootstrap.csv')
    require(not d.duplicated(['dataset','arm','campaign','fold']).any(),'Execução duplicada no índice')
    if root is not None:
        root=root.resolve()
    out=dict(mode='aggregates' if root is None else 'paired_predictions',n_runs=len(d),
        n_comparisons=len(b), units='F1 [0,1], seconds, percent',
        definitions={'budget':'SPURS - Raw-budget','raw2':'SPURS - Raw@2',
        'gain_full':'Raw-budget - Raw@2','rare_minus_mid':'delta(rare) - delta(mid)',
        'RoBERTa_minus_ModernBERT':'contrast(RoBERTa) - contrast(ModernBERT)'},
        checks=audit_counts(d,root))
    for ds,(k,seeds) in DATASETS.items():
        arms,expected,stats=specs(d,b,ds)
        out[ds]=dict(from_csv=stats)
        if root is None:
            continue
        n={x['n'] for x in stats.values()}
        require(len(n)==1, f'N inconsistente em {ds}')
        codes,labels,diag=predictions(root,ds,arms,expected,n.pop())
        groups=group_columns(d,labels) if ds=='reuters90' else None
        if groups is not None:
            diag['groups_Y1_IS_rare_mid_frequent']=labels[groups].tolist()
        fd=pd.DataFrame(diag['fold_metrics'])
        for seed in seeds:
            for e in ENC:
                part=fd[(fd.seed==seed)&(fd.encoder==e)].groupby('arm').f1_fixed.mean()
                for ctl in ('budget','raw2'):
                    stats[f'{seed}/{e}/{ctl}']['foldmean_delta_fixed']=float(part.spurs-part[ctl])
        boot=bootstrap(codes,k,ds,groups)
        discrepancy=max(abs(boot[key+'/macro']['ci90'][i]-v['ci90_from_csv'][i])
                        for key,v in stats.items() for i in (0,1))
        out[ds].update(diagnostics=diag,n_bootstrap=NBOOT,seed=42,nominal_level=0.90,
            max_abs_ci_difference_vs_csv=discrepancy,check_ci='OK' if discrepancy<1e-7 else 'REVIEW',
            paired_contrasts=boot)
    return out


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data',type=Path,default=Path('data'))
    ap.add_argument('--root',type=Path,help='Raiz dos caminhos da coluna dir, com runpod_results/')
    args=ap.parse_args()
    print(json.dumps(run(args.data,args.root),indent=2,ensure_ascii=False,allow_nan=False))
