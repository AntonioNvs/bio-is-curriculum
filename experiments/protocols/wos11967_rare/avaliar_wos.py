"""Compara uma combinação de encoder e semente em cinco folds, sem treinar.

python avaliar_wos.py /dados/wos11967 /resultados/roberta/42 --saida resumo_roberta_42
A pasta de resultados deve conter fold0/min2.csv, fold0/min5.csv, fold0/spurs.csv
e o mesmo para fold1 a fold4. Use os CSVs predictions_test.csv do projeto.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
try:  # vendored into the package so the runner can import load_rare_fold
    from bio_is_curriculum.data.wos_raro import read_xy
except ImportError:  # standalone use, with wos_raro.py beside this file
    from wos_raro import read_xy

LABELS = np.arange(33)
ARMS = ('min2', 'min5', 'spurs')
DIFFS = (('min5', 'min2'), ('spurs', 'min5'), ('spurs', 'min2'))


def paired_table(scores):
    out = dict(scores)
    for a, b in DIFFS:
        out[f'{a}_minus_{b}_pp'] = scores[a] - scores[b]
    return out


def evaluate(root, preds, out, masks):
    _, y = read_xy(root)
    detail, actual = [], []
    predicted = {a: [] for a in ARMS}
    with np.load(Path(masks) / 'indices.npz', allow_pickle=False) as idx:
        for f in range(5):
            test = idx[f'test_{f}']
            gold = y[test]
            support = np.bincount(y[idx[f'train_{f}']], minlength=33)
            if sorted(support[support < 5]) != [2]*4 + [3]*3 + [4]*4:
                raise ValueError(f'Fold {f} com distribuição de treino inesperada')
            actual.append(gold)
            scores = {}
            for arm in ARMS:
                file = Path(preds) / f'fold{f}' / f'{arm}.csv'
                df = pd.read_csv(file).sort_values('idx')
                if not np.array_equal(df.idx, np.arange(len(gold))) or not np.array_equal(df.y_true, gold):
                    raise ValueError(f'Índices ou gabarito divergentes em {file}')
                if not df.y_pred.isin(LABELS).all():
                    raise ValueError(f'Predições inválidas em {file}')
                p = df.y_pred.to_numpy(dtype=int)
                predicted[arm].append(p)
                scores[arm] = 100 * f1_score(gold, p, labels=LABELS, average=None, zero_division=0)
            detail.append(pd.DataFrame(dict(fold=f, label=LABELS, n_train_unique=support,
                n_test=np.bincount(gold, minlength=33), **paired_table(scores))))
    table = pd.concat(detail, ignore_index=True)
    rare = table.n_train_unique < 5
    if rare.sum() != 55 or table.loc[rare,'label'].nunique() != 33:
        raise ValueError('Máscaras incompatíveis')
    def summarize(r):
        return paired_table({k: r[k].mean() for k in ARMS})
    rows = {name: summarize(table[mask]) for name, mask in
            [('rare',rare),('other',~rare)] + [(f'k{n}',table.n_train_unique == n) for n in (2,3,4)]}
    rows['pooled_all'] = paired_table({k: 100 * f1_score(np.concatenate(actual), np.concatenate(predicted[k]),
        labels=LABELS, average='macro', zero_division=0) for k in ARMS})
    summary = pd.DataFrame.from_dict(rows, orient='index')
    out = Path(out)
    out.mkdir(exist_ok=False, parents=True)
    table.to_csv(out/'por_classe_fold.csv', index=False, float_format='%.8f')
    summary.to_csv(out/'resumo.csv', index_label='group', float_format='%.8f')
    print(summary.round(3).to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset_dir', type=Path)
    parser.add_argument('predictions', type=Path)
    parser.add_argument('--saida', type=Path, required=True)
    parser.add_argument('--mascaras', type=Path, default=Path(__file__).resolve().parent/'wos11967')
    args = parser.parse_args()
    evaluate(args.dataset_dir, args.predictions, args.saida, args.mascaras)
