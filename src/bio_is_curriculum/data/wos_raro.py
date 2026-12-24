"""Gera e confere as máscaras WOS11967. Não treina modelos.

    python wos_raro.py /caminho/wos11967 --saida conferido

As partições oficiais pareadas são as do pacote de 22/12. Se um hash divergir,
o script interrompe a leitura. O diretório de saída deve ser novo.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedShuffleSplit

HASHES = {
    "texts.txt": "1bbd3eec85df521561b378fbfb6ba9334358b2fc5bd8c13e56b470b441c71c2e",
    "score.txt": "0b517fb3c0f4b849235df3ccd29403a5760b513cd5a4af8206be7fc8527837e5",
    "splits/split_5.pkl": "8edf113738d5026c74a3040f381d7965068f74132606150fc9c81076417c24a5",
}
SEED = 20261224
BATCH = 32


def verified(root, name):
    data = (Path(root) / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != HASHES[name]:
        raise ValueError(f"Arquivo diferente do usado na conferência: {name}")
    return data


def read_xy(root):
    texts = [x.strip() for x in verified(root, "texts.txt").decode("utf-8").split("\n")]
    if texts[-1] == "":
        texts.pop()
    y = np.array([int(x) for x in verified(root, "score.txt").decode().splitlines()])
    if len(texts) != 11967 or len(set(texts)) != 11967 or y.shape != (11967,) or not np.array_equal(np.unique(y), np.arange(33)):
        raise ValueError("Tamanho, rótulos ou textos inesperados.")
    return texts, y


def prepare(root, dest):
    texts, y = read_xy(root)
    # Instantâneo local confiável, validado byte a byte pelo hash antes da leitura.
    splits = pd.read_pickle(io.BytesIO(verified(root, "splits/split_5.pkl")))
    arrays = {}
    counts = []
    for f in range(5):
        row = splits.loc[splits.fold_id == f].iloc[0]
        tr, te = np.asarray(row.train_idxs), np.asarray(row.test_idxs)
        assert np.array_equal(np.sort(np.r_[tr, te]), np.arange(len(y)))
        val_split = StratifiedShuffleSplit(n_splits=2, test_size=0.10, random_state=2018)
        tr_rel, val_rel = list(val_split.split(tr, y[tr]))[-1]
        train, val = tr[tr_rel], tr[val_rel]
        assert set(train).isdisjoint(te) and set(train).isdisjoint(val)
        assert np.bincount(y[train]).min() >= 5
        arrays[f"train_full_{f}"] = train
        arrays[f"test_{f}"] = te
        arrays[f"val_{f}"] = val
        counts.append(np.bincount(y[train]))
    assert np.array_equal(np.sort(np.concatenate([arrays[f'test_{i}'] for i in range(5)])), np.arange(len(y)))
    # 33 classes, 55 pares classe/fold. Cada classe aparece uma ou duas vezes.
    # 4 x 2, 3 x 3 e 4 x 4 documentos = 33 únicos, 22 cópias para chegar a 55.
    # Aceitar a primeira alocação que conserva o número de lotes em todos os folds.
    def batches(n):
        return (n + BATCH - 1) // BATCH
    rng = np.random.default_rng(SEED)
    for trial in range(1, 100001):
        groups = np.r_[rng.permutation(33), rng.permutation(33)[:22]].reshape(5, 11)
        sizes = [int(c.sum() - c[g].sum() + 33) for c, g in zip(counts, groups)]
        if all(batches(n) == batches(n+22) for n in sizes):
            break
    else:
        raise ValueError("Nenhum sorteio admissível.")
    rows, summary = [], []
    rng = np.random.default_rng(SEED+1)
    for f, group in enumerate(groups):
        train = arrays[f'train_full_{f}']
        val, te = arrays[f'val_{f}'], arrays[f'test_{f}']
        keep = ~np.isin(y[train], group)
        plan = {}
        for label, k in zip(group, rng.permutation([2]*4+[3]*3+[4]*4)):
            candidates = np.flatnonzero(y[train] == label)
            ix = np.sort(rng.choice(candidates, size=int(k), replace=False))
            keep[ix] = True
            plan[int(label)] = int(k)
            rows.append([f,int(label),len(candidates),int(k)," ".join(map(str,train[ix]))])
        kept = train[keep]
        arrays[f'train_{f}'] = kept
        assert len(kept) == sizes[f]
        actual = np.bincount(y[kept], minlength=33)
        assert all(actual[c] == plan.get(c,counts[f][c]) for c in range(33))
        assert batches(len(kept)) == batches(len(kept)+22)
        assert all(np.bincount(y[te],minlength=33)>0)
        summary.append(dict(fold=f,train_full=len(train),train_min2=len(kept),
            train_min5=len(kept)+22,valid=len(val),test=len(te),test_rare=int(np.isin(y[te],group).sum()),
            raw_updates_3_epochs=3*batches(len(kept))))
    dest = Path(dest)
    dest.mkdir(parents=True,exist_ok=False)
    with (dest/'mascaras.csv').open('w',encoding='utf-8',newline='') as fh:
        w=csv.writer(fh,lineterminator='\n')
        w.writerow(['fold','label','n_before','k_unique','row_ids_zero_based'])
        w.writerows(sorted(rows))
    np.savez_compressed(dest/'indices.npz', **arrays)
    info = dict(seed=SEED, first_eligible_draw=trial, batch_size=BATCH, folds=summary)
    (dest/'conferencia.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(info,indent=2))


def load_rare_fold(dataset_dir, mask_dir, fold):
    """Substitui a carga e a partição inicial do runner apenas para a nova condição.

    Devolve as chaves de split_train_val e, em seguida, X_test, y_test, texts_test.
    Ainda não há repetições. Aplicar o tratamento específico de cada braço depois.
    """
    if fold not in range(5):
        raise ValueError("Fold deve estar entre 0 e 4.")
    texts,y = read_xy(dataset_dir)
    with np.load(Path(mask_dir)/'indices.npz',allow_pickle=False) as a:
        tr,va,te = [a[f'{role}_{fold}'] for role in ('train','val','test')]
        full=a[f'train_full_{fold}']
    assert np.array_equal(np.sort(np.r_[full,va,te]),np.arange(len(y)))
    assert len(np.unique(tr)) == len(tr) and np.isin(tr,full).all()
    support=np.bincount(y[tr],minlength=33)
    assert sorted(support[support<5].tolist()) == [2]*4+[3]*3+[4]*4
    t,v,e = [[texts[i] for i in ix] for ix in (tr,va,te)]
    vec = TfidfVectorizer(sublinear_tf=True,min_df=2,max_df=0.95,stop_words='english')
    X=vec.fit_transform(t)
    split = dict(X_train=X,y_train=y[tr],texts_train=t,y_texts_train=y[tr].copy(),
                 X_val=vec.transform(v),y_val=y[va],texts_val=v,y_texts_val=y[va].copy())
    return split,vec.transform(e),y[te],e


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset_dir',type=Path)
    parser.add_argument('--saida',type=Path,required=True)
    opts=parser.parse_args()
    prepare(opts.dataset_dir,opts.saida)
