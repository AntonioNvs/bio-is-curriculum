#!/usr/bin/env python3
"""Sobreposição de textos entre treino e teste no Reuters-90 achatado — impacto nos contrastes.

O Reuters-90 deste benchmark é multirrótulo achatado: um registro por par
(documento, rótulo). Os folds externos são feitos por REGISTRO, então o mesmo texto
pode cair no treino com o rótulo A e no teste com o rótulo B. O modelo aprende
texto -> A e é punido no registro B (e ganha um FP em A), qualquer que seja o braço.
Este script mede:

  1. quantos registros de teste têm o texto idêntico no conjunto efetivamente
     treinado (treino externo, pós min-2 e pós split de validação 90/10), separando
     "mesmo rótulo" de "só rótulo diferente", e quantos têm o texto repetido no
     próprio teste (documento multirrótulo inteiro no teste);
  2. em que faixas/categorias de exposição ao vazamento da sonda isso cai;
  3. como cada braço responde a esses registros (fração em que prevê um rótulo que
     o texto idêntico tem no treino);
  4. os contrastes pareados SPURS - Raw-min5 e SPURS - Raw-budget (macro, faixas e
     as categorias de exposição: 18 classes expostas em 5/5 folds vs. as outras 12
     raras) em três versões do teste:
       - completo;
       - sem os registros cujo texto está no treino só com outro rótulo;
       - sem qualquer registro cujo texto está no treino;
     e numa métrica leniente, que conta como acerto prever QUALQUER rótulo
     verdadeiro do documento (o conjunto de rótulos do texto no corpus).

Só leitura: rótulos, textos, splits e predictions_test.csv. Nada é ajustado.

Uso:
    .venv/bin/python analysis/paper/train_test_text_overlap.py \
        --data analysis/paper/out --root . --out analysis/paper/out/train_test_text_overlap.json
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from SPURS_auditoria_Y16 import f1, group_columns  # noqa: E402
from min5_balance_audit import ENC, SEEDS, load_codes  # noqa: E402
from bio_is_curriculum.data.loader import DatasetLoader  # noqa: E402
from bio_is_curriculum.data.preprocessing import BIOIS_STRATKFOLD_SPLITS, VAL_SPLIT_SEED  # noqa: E402
from bio_is_curriculum.data.rare_class_upsampling import upsample_min_per_class  # noqa: E402

RANDOM_STATE = 42
NBOOT, SEED, BLOCK, K = 10_000, 42, 64, 90
ROLES = ('spurs', 'budget', 'min5')


def trained_ids(scores, tr):
    """IDs efetivamente treinados (pós min-2 + split 90/10) e contagens por classe."""
    y = np.asarray([scores[i] for i in tr])
    ids2, y2, _, _ = upsample_min_per_class(tr.reshape(-1, 1), y, min_count=2, random_state=RANDOM_STATE)
    sss = StratifiedShuffleSplit(n_splits=2, test_size=0.1, random_state=VAL_SPLIT_SEED)
    for a, _ in sss.split(ids2, y2):
        pass
    return np.unique(ids2[a].ravel()), Counter(y2[a].tolist())


def run(data, root, out):
    index = pd.read_csv(data / 'runs_index.csv')
    loader = DatasetLoader(str(root / 'datasets'), 'reuters90')
    texts, scores = loader.load_texts_and_scores()
    splits = loader.load_splits(n_splits=5)
    codes, labels = load_codes(index, root)
    groups = group_columns(index, labels)
    pos = {int(c): j for j, c in enumerate(labels)}
    band_of = np.empty(K, dtype=object)
    for g, row in zip(('rare', 'mid', 'frequent'), groups):
        band_of[row] = g

    # rótulos verdadeiros de cada texto no corpus inteiro (o "documento")
    doc_labels = defaultdict(set)
    for t, s in zip(texts, scores):
        doc_labels[t].add(int(s))

    cat_rows, lenient_pred, text_id = [], {}, {}
    exposed_folds = Counter()
    test_label_pos = []
    for fold in range(5):
        row = splits[splits.fold_id == fold].iloc[0]
        tr, te = np.asarray(list(row.train_idxs)), np.asarray(list(row.test_idxs))
        ids_tr, cnt = trained_ids(scores, tr)
        for c, n in cnt.items():
            if n < BIOIS_STRATKFOLD_SPLITS:
                exposed_folds[int(c)] += 1
        train_lab = defaultdict(set)
        for i in ids_tr:
            train_lab[texts[i]].add(int(scores[i]))
        test_count = Counter(texts[i] for i in te)
        for i in te:
            t, s = texts[i], int(scores[i])
            tl = train_lab.get(t, set())
            cat_rows.append(dict(
                fold=fold, label=s, tid=text_id.setdefault(t, len(text_id)),
                same=s in tl, other_only=bool(tl) and s not in tl, any_train=bool(tl),
                multi_in_test=test_count[t] > 1,
                train_other_pos=sorted(pos[c] for c in tl - {s}),
                doc_pos=sorted(pos[c] for c in doc_labels[t])))
            test_label_pos.append(pos[s])
    df = pd.DataFrame(cat_rows)
    n = len(df)
    truth = codes[(42, 'ModernBERT', 'spurs')] // K
    assert np.array_equal(truth, np.asarray(test_label_pos)), 'ordem do teste != predictions_test.csv'

    cat_of = np.empty(K, dtype=object)
    for j, c in enumerate(labels):
        e = exposed_folds[int(c)]
        cat_of[j] = ('exposed_5of5' if e == 5 else 'exposed_1to4' if e > 0 else
                     'rare_never' if band_of[j] == 'rare' else band_of[j])
    cats = {name: np.flatnonzero(cat_of == name) for name in
            ('exposed_5of5', 'exposed_1to4', 'rare_never', 'mid', 'frequent')}
    cats['rare_other12'] = np.concatenate([cats['exposed_1to4'], cats['rare_never']])
    assert len(cats['exposed_5of5']) == 18 and len(cats['rare_other12']) == 12

    # 1-2. contagens por faixa / categoria
    df['band'] = band_of[truth]
    df['cat'] = cat_of[truth]
    df.loc[df.cat.isin(['exposed_1to4', 'rare_never']), 'cat12'] = 'rare_other12'
    df.loc[df.cat == 'exposed_5of5', 'cat12'] = 'exposed_5of5'

    def tab(col):
        g = df.groupby(col)
        return {k: dict(n_test=int(len(v)), same_label=int(v.same.sum()),
                        other_label_only=int(v.other_only.sum()), any_train_text=int(v.any_train.sum()),
                        multi_label_doc_in_test=int(v.multi_in_test.sum()),
                        share_other_label_only=float(v.other_only.mean()))
                for k, v in g}
    counts = dict(all=tab(lambda _: 'all'), by_band=tab('band'), by_category=tab('cat'), by_cat12=tab('cat12'))

    # 3. resposta dos braços aos registros com rótulo conflitante no treino
    oth = df.other_only.to_numpy()
    tro = df.train_other_pos.to_numpy()
    behaviour = {}
    for enc in ENC:
        for seed in SEEDS:
            for role in ROLES:
                p = codes[(seed, enc, role)] % K
                hit_train_label = np.array([p[i] in tro[i] for i in np.flatnonzero(oth)])
                correct = p[oth] == truth[oth]
                behaviour[f'{seed}/{enc}/{role}'] = dict(
                    n=int(oth.sum()), predicts_train_label_of_same_text=float(hit_train_label.mean()),
                    correct=float(correct.mean()),
                    correct_rare=float(correct[np.isin(truth[oth], groups[0])].mean()),
                    predicts_train_label_rare=float(hit_train_label[np.isin(truth[oth], groups[0])].mean()))

    # 4. contrastes pareados em versões do teste e na métrica leniente
    doc = df.doc_pos.to_numpy()
    in_doc = {}
    for key, code in codes.items():
        t, p = code // K, code % K
        in_doc[key] = np.array([p[i] in doc[i] for i in range(n)])
        lenient_pred[key] = (t * K + np.where(in_doc[key], t, p)).astype(np.int32)

    # 5. desfecho de cada linha: exato / outro rótulo verdadeiro do documento / errado,
    #    e o SPURS com as divergências "escolha entre rótulos verdadeiros" revertidas
    #    para a predição da referência (só sobram as linhas em que um braço acerta um
    #    rótulo do documento e o outro não).
    outcome = {}
    neutral = {}
    rare_rows = np.isin(truth, groups[0])
    row_sets = dict(rare=rare_rows, exposed_5of5=np.isin(truth, cats['exposed_5of5']),
                    rare_other12=np.isin(truth, cats['rare_other12']))
    for enc in ENC:
        for seed in SEEDS:
            for role in ROLES:
                key = (seed, enc, role)
                p = codes[key] % K
                o = np.where(p == truth, 'exact', np.where(in_doc[key], 'other_true_label', 'wrong'))
                outcome[key] = o
            ps = codes[(seed, enc, 'spurs')] % K
            for ref in ('min5', 'budget'):
                pr = codes[(seed, enc, ref)] % K
                swap = (ps != pr) & in_doc[(seed, enc, 'spurs')] & in_doc[(seed, enc, ref)]
                neutral[(seed, enc, ref)] = (truth * K + np.where(swap, pr, ps)).astype(np.int32)
    row_outcomes = {}
    for enc in ENC:
        for seed in SEEDS:
            for role in ROLES:
                o = outcome[(seed, enc, role)]
                row_outcomes[f'{seed}/{enc}/{role}'] = {
                    name: dict(Counter(o[m].tolist())) for name, m in row_sets.items()}
                # predições numa classe rara feitas em linhas de OUTRA classe: o rótulo
                # previsto é um rótulo verdadeiro do documento?
                p = codes[(seed, enc, role)] % K
                fp_rare = np.isin(p, groups[0]) & (p != truth)
                row_outcomes[f'{seed}/{enc}/{role}']['fp_into_rare'] = dict(
                    n=int(fp_rare.sum()), true_label_of_doc=int((fp_rare & in_doc[(seed, enc, role)]).sum()))

    def stat_for(pool, code_map):
        present = np.unique(truth[pool])
        cols = {name: np.intersect1d(c, present) for name, c in cats.items()}
        cols['macro'] = present
        cols['rare'] = np.intersect1d(groups[0], present)

        def stat(ids):
            res = {}
            for enc in ENC:
                for seed in SEEDS:
                    pf = {r: f1(code_map[(seed, enc, r)], K, ids) for r in ROLES}
                    for ref in ('min5', 'budget'):
                        # code_map pode trazer um SPURS específico do par (neutralizado)
                        sp = (f1(code_map[(seed, enc, f'spurs_vs_{ref}')], K, ids)
                              if (seed, enc, f'spurs_vs_{ref}') in code_map else pf['spurs'])
                        d = sp - pf[ref]
                        for name, c in cols.items():
                            res[f'{seed}/{enc}/spurs_minus_{ref}/{name}'] = d[:, c].mean(1)
                        res[f'{seed}/{enc}/spurs_minus_{ref}/exposed18_minus_other12'] = (
                            d[:, cols['exposed_5of5']].mean(1) - d[:, cols['rare_other12']].mean(1))
            for enc in ENC:
                for ref in ('min5', 'budget'):
                    for name in list(cols) + ['exposed18_minus_other12']:
                        res[f'mean3/{enc}/spurs_minus_{ref}/{name}'] = np.mean(
                            [res[f'{s}/{enc}/spurs_minus_{ref}/{name}'] for s in SEEDS], axis=0)
            return res
        return stat, {k: int(len(v)) for k, v in cols.items()}

    def paired(stat, pool):
        point = {k: float(v[0]) for k, v in stat(pool[None, :]).items()}
        rng = np.random.default_rng(SEED)
        acc = {k: [] for k in point}
        for i in range(0, NBOOT, BLOCK):
            b = min(BLOCK, NBOOT - i)
            for k, v in stat(pool[rng.integers(0, len(pool), size=(b, len(pool)), dtype=np.int64)]).items():
                acc[k].append(v)
        outd = {}
        for k, v in point.items():
            lo, hi = np.percentile(np.concatenate(acc[k]), [5, 95])
            outd[k] = dict(delta=v, ci90=[float(lo), float(hi)], excludes_zero=bool(lo > 0 or hi < 0))
        return outd

    neutral_map = dict(codes)
    for (seed, enc, ref), c in neutral.items():
        neutral_map[(seed, enc, f'spurs_vs_{ref}')] = c
    variants = {}
    for name, keep, code_map in (
            ('all_test', np.ones(n, bool), codes),
            ('excl_other_label_train_text', ~df.other_only.to_numpy(), codes),
            ('excl_any_train_text', ~df.any_train.to_numpy(), codes),
            ('excl_multilabel_docs', np.array([len(x) == 1 for x in doc]), codes),
            ('lenient_any_true_label', np.ones(n, bool), lenient_pred),
            ('label_choice_neutralized', np.ones(n, bool), neutral_map)):
        pool = np.flatnonzero(keep)
        stat, ncols = stat_for(pool, code_map)
        variants[name] = dict(n_test=int(len(pool)), n_classes=ncols, contrasts=paired(stat, pool))
        print(f'{name}: n={len(pool)}', flush=True)

    # 6. avaliação por DOCUMENTO (multirrótulo, top-1): as linhas do mesmo texto no
    #    mesmo fold de teste viram um documento com conjunto de rótulos L e uma
    #    predição p. TP[p] se p in L, FP[p] se p not in L, FN[c] para c in L, c != p.
    #    Igual ao protocolo por linha, exceto que prever OUTRO rótulo verdadeiro do
    #    documento deixa de contar como falso positivo.
    from scipy import sparse
    unit = df.groupby(['fold', 'tid']).ngroup().to_numpy()
    n_doc = int(unit.max()) + 1
    first = np.unique(unit, return_index=True)[1]
    lab_sets = [set() for _ in range(n_doc)]
    for u, t in zip(unit, truth):
        lab_sets[u].add(int(t))
    mats = {}
    for key, code in codes.items():
        p = code % K
        pu = np.full(n_doc, -1)
        for u, pi in zip(unit, p):
            assert pu[u] in (-1, pi), 'texto idêntico com predições diferentes no mesmo fold'
            pu[u] = pi
        tp_r, tp_c, fp_r, fp_c, fn_r, fn_c = [], [], [], [], [], []
        for u in range(n_doc):
            if pu[u] in lab_sets[u]:
                tp_r.append(u); tp_c.append(pu[u])
            else:
                fp_r.append(u); fp_c.append(pu[u])
            for c in lab_sets[u] - {int(pu[u])}:
                fn_r.append(u); fn_c.append(c)
        mk = lambda r, c: sparse.csr_matrix((np.ones(len(r)), (r, c)), shape=(n_doc, K))  # noqa: E731
        mats[key] = (mk(tp_r, tp_c), mk(fp_r, fp_c), mk(fn_r, fn_c))
    doc_band = {name: c for name, c in cats.items()}
    doc_band['macro'], doc_band['rare'] = np.arange(K), groups[0]

    def doc_stat(ids):
        mult = np.stack([np.bincount(r, minlength=n_doc) for r in ids]).astype(float)
        res = {}
        pf = {}
        for key, (tp, fp, fn) in mats.items():
            a, b, c = (np.asarray((sparse.csr_matrix(mult) @ m).todense()) for m in (tp, fp, fn))
            den = 2 * a + b + c
            pf[key] = np.divide(2 * a, den, out=np.zeros_like(a), where=den > 0)
        for enc in ENC:
            for seed in SEEDS:
                for ref in ('min5', 'budget'):
                    d = pf[(seed, enc, 'spurs')] - pf[(seed, enc, ref)]
                    for name, c in doc_band.items():
                        res[f'{seed}/{enc}/spurs_minus_{ref}/{name}'] = d[:, c].mean(1)
                    res[f'{seed}/{enc}/spurs_minus_{ref}/exposed18_minus_other12'] = (
                        d[:, cats['exposed_5of5']].mean(1) - d[:, cats['rare_other12']].mean(1))
        for enc in ENC:
            for ref in ('min5', 'budget'):
                for name in list(doc_band) + ['exposed18_minus_other12']:
                    res[f'mean3/{enc}/spurs_minus_{ref}/{name}'] = np.mean(
                        [res[f'{s}/{enc}/spurs_minus_{ref}/{name}'] for s in SEEDS], axis=0)
        return res

    variants['doc_level_multilabel_top1'] = dict(
        n_test=n_doc, n_classes={k: int(len(v)) for k, v in doc_band.items()},
        contrasts=paired(doc_stat, np.arange(n_doc)))
    print(f'doc_level_multilabel_top1: n_docs={n_doc} (first rows {len(first)})', flush=True)

    result = dict(
        dataset='reuters90', n_test=n, corpus_rows=len(texts), corpus_unique_texts=len(set(texts)),
        corpus_texts_with_multiple_labels=int(sum(len(v) > 1 for v in doc_labels.values())),
        categories={k: [int(labels[j]) for j in v] for k, v in cats.items()},
        counts=counts, arm_behaviour_on_conflicting_rows=behaviour, row_outcomes=row_outcomes,
        test_rows_from_multilabel_docs=int(sum(len(x) > 1 for x in doc)),
        rare_test_rows_from_multilabel_docs=int(sum(len(x) > 1 for x, r in zip(doc, rare_rows) if r)),
        variants=variants,
        n_bootstrap=NBOOT, seed=SEED, ci_level=0.90,
        note=('treino = conjunto efetivamente treinado (treino externo pós min-2 e pós split 90/10; '
              'a validação não entra). Categorias de exposição = classes com < 5 registros nesse '
              'conjunto (as que o min-5 duplica antes da CV interna da sonda).'))
    text = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False, default=int)
    if out:
        out.write_text(text + '\n', encoding='utf-8')
        print(f'wrote {out}')
    else:
        print(text)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', type=Path, default=Path('analysis/paper/out'))
    ap.add_argument('--root', type=Path, default=Path('.'))
    ap.add_argument('--out', type=Path, default=None)
    args = ap.parse_args()
    run(args.data, args.root.resolve(), args.out)
