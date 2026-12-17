#!/usr/bin/env python3
"""Checagem de CPU: a CV interna do sonda BIO-IS com e sem vazamento — Reuters-90.

Roda SOMENTE no pod (CPU). Ele ajusta o sonda TF-IDF/LR e o seletor BIO-IS, o que
é proibido na máquina local (ver memória "no-experiments-on-local-machine").

Por fold externo (5), reconstruímos o pipeline real sem treinar o transformer:

  1. ``load_aligned_fold`` + ``split_train_val`` (min-2 + SSS 90/10 seed 2018) +
     ``maybe_upsample_for_biois`` (min-5) -> a entrada exata do seletor (X5, y5,
     textos5);
  2. predição OOF do sonda sob CINCO variantes de CV:
       ORIG      StratifiedKFold(5, shuffle, rs=42)           -> o pipeline atual (vaza)
       LEAKFREE  StratifiedGroupKFold por (texto, rótulo)     -> o que o y17 roda
       PURGED    OOF só nos documentos originais, propagado    -> limpeza máxima
       TEXT      StratifiedGroupKFold por texto (une rótulos)  -> sensibilidade multirrótulo
       RESHUFFLE StratifiedKFold(5, shuffle, rs=43)            -> placebo de variância de fold
  3. cada probas vai para um ``PrecomputedBIOIS(beta=0.3, theta=0.2)`` (mesma
     seleção do código real), depois refill min-5 + sinais + fases do currículo
     (``extract_biois_curriculum_signals`` + ``BIOISDiscreteCurriculum._build_phases``
     + ``balance_phase_indices``) — tudo CPU;
  4. valida ORIG contra ``instance_selection.json`` e ``phase_membership.json``
     persistidos (contagem por classe idêntica nos 5 folds) — a âncora de fidelidade;
  5. difere cada variante contra ORIG, POR CLASSE (90): linhas removidas na
     seleção, contagem por fase, peso médio da fase hard e "noise" médio.

Decisão que informa: se LEAKFREE (ou PURGED) mudar seleção/pesos nas classes
expostas (as 18 com < 5 registros de treino em todos os folds, mais as 4 em 1-4
folds), o vazamento pode ser causal e o re-treino (y17) se justifica; se nada
mudar, o vazamento não deixou marca no que o SPURS vê.

Uso (no pod):
    uv run python analysis/paper/leakfree_probe_check.py \
        --data analysis/paper/out --root . \
        --out analysis/paper/out/leakfree_probe_check.json
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.utils.multiclass import unique_labels

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bio_is_curriculum.curriculum.class_balance import balance_phase_indices  # noqa: E402
from bio_is_curriculum.curriculum.methods.biois_discrete import BIOISDiscreteCurriculum  # noqa: E402
from bio_is_curriculum.data.loader import DatasetLoader  # noqa: E402
from bio_is_curriculum.data.preprocessing import (  # noqa: E402
    BIOIS_STRATKFOLD_SPLITS, VAL_SPLIT_SEED, duplicate_groups,
    maybe_upsample_for_biois, split_train_val,
)
from bio_is_curriculum.data.rare_class_upsampling import upsample_min_per_class  # noqa: E402
from bio_is_curriculum.selection.biois import BIOIS  # noqa: E402
from bio_is_curriculum.signals.oracle_margin import oof_lr_probas  # noqa: E402

RANDOM_STATE = 42
BETA, THETA = 0.3, 0.2
CBETA = 0.5
Q_LOW, Q_MID, Q_HIGH = 0.3, 0.6, 0.95
K = 90
VARIANTS = ("ORIG", "LEAKFREE", "PURGED", "TEXT", "RESHUFFLE")


class PrecomputedBIOIS(BIOIS):
    """BIOIS real, mas com probas OOF trocadas por uma variante de CV.

    ``select_end`` e ``identifyNoiseByLowerNNEntropy`` são os da classe base; só
    ``fitting_alpha`` muda para injetar as probas pré-computadas. Assim a seleção
    é idêntica ao pipeline, apenas com uma origem diferente de probas.
    """

    def __init__(self, probas, *a, **kw):
        super().__init__(*a, **kw)
        self._probas = probas

    def fitting_alpha(self, X, y):
        import copy

        probaEveryone = self._probas
        self.classes_ = unique_labels(y)
        pred = np.argmax(probaEveryone, axis=1)
        y_proba_of_pred = np.array([probaEveryone[l][pred[l]] for l in range(X.shape[0])])
        self._probaEveryone = copy.copy(probaEveryone)
        self._pred = copy.copy(pred)
        self._y_proba_of_pred = copy.copy(y_proba_of_pred)
        correctPredictedProba = copy.copy(y_proba_of_pred)
        correctPredictedProba[pred != y] = 0.
        total = float(np.sum(correctPredictedProba))
        if total <= 0.0:
            return np.zeros_like(correctPredictedProba, dtype=np.float64)
        return correctPredictedProba / total


def _probe_variant(name, X5, y5, texts5):
    """probas OOF (n x n_classes) para uma variante de CV do sonda."""
    if name == "ORIG":
        return oof_lr_probas(X5, y5, random_state=RANDOM_STATE)
    if name == "RESHUFFLE":
        return oof_lr_probas(X5, y5, random_state=RANDOM_STATE + 1)
    if name == "LEAKFREE":
        g = duplicate_groups(y5, texts=texts5, X=X5)
        return oof_lr_probas(X5, y5, random_state=RANDOM_STATE, groups=g)
    if name == "TEXT":
        ids = {t: i for i, t in enumerate(texts5)}
        g = np.array([ids[t] for t in texts5], dtype=np.int64)
        return oof_lr_probas(X5, y5, random_state=RANDOM_STATE, groups=g)
    if name == "PURGED":
        first = {}                     # (texto, rótulo) -> índice da primeira ocorrência
        order = []                     # por linha: índice da primeira ocorrência
        for i, (t, c) in enumerate(zip(texts5, y5.tolist())):
            if (t, c) not in first:
                first[(t, c)] = i
            order.append(first[(t, c)])
        uni = np.array(sorted(set(order)), dtype=np.int64)
        p_uni = oof_lr_probas(X5[uni], y5[uni], random_state=RANDOM_STATE)
        rank = {v: j for j, v in enumerate(uni)}   # índice de linha -> posição em uni
        return p_uni[[rank[i] for i in order]]
    raise ValueError(name)


def _selection_removed(probas, X5, y5):
    sel = PrecomputedBIOIS(probas, beta=BETA, theta=THETA, random_state=RANDOM_STATE)
    sel.fit(X5, y5)
    removed = Counter(y5[~sel.mask].tolist())
    return sel, dict(removed)


def _phases(sel, X5, y5, texts5):
    """Refill min-5 + sinais + fases do currículo (sem treinar). Devolve contagens
    e pesos POR CLASSE."""
    idx = sel.sample_indices_
    cl_sel = SimpleNamespace(
        _probaEveryone=sel._probaEveryone[idx],
        _pred=sel._pred[idx],
    )
    X_cl = X5[idx]
    y_cl = y5[idx]
    texts_cl = [texts5[i] for i in idx]
    X_cl, y_cl, st_post, texts_cl = upsample_min_per_class(
        X_cl, y_cl, min_count=BIOIS_STRATKFOLD_SPLITS,
        random_state=RANDOM_STATE, texts=texts_cl,
    )
    y_cl = np.asarray(y_cl)
    dup = st_post.dup_row_idx
    ext = SimpleNamespace(
        _probaEveryone=np.concatenate([cl_sel._probaEveryone, cl_sel._probaEveryone[dup]]),
        _pred=np.concatenate([cl_sel._pred, cl_sel._pred[dup]]),
    )
    cur = BIOISDiscreteCurriculum(
        beta=CBETA, q_low=Q_LOW, q_mid=Q_MID, q_high=Q_HIGH,
        random_state=RANDOM_STATE, margin_weight=0.6, entropy_weight=0.4,
        length_weight=0.25, noise_weight_phases=('hard',),
        phase_max_lengths=(96, 160, 256),
    )
    r, e = cur._extract_signals(ext, y_cl)   # também preenche cur._noise_
    noise = cur._noise_
    cur._y_build = y_cl
    phases = cur._build_phases(r, e)
    cov = -e

    out = dict(selected_by_class=dict(Counter(y_cl.tolist())), total=int(len(y_cl)),
               per_phase={}, hard_weight_by_class=[None] * K, noise_by_class=[None] * K)
    for ph in phases:
        idx_p, w_p, _ = balance_phase_indices(ph["indices"], y_cl, ph["weights"], score=cov)
        out["per_phase"][ph["name"]] = dict(Counter(y_cl[idx_p].tolist()))
    # peso médio da fase hard por classe (sobre as linhas da fase), e noise médio
    # por classe (sobre o y_cl completo): os dois canais que o sinal vazado altera.
    hard = [ph for ph in phases if ph["name"] == "hard"][0]
    idx_h, w_h, _ = balance_phase_indices(hard["indices"], y_cl, hard["weights"], score=cov)
    for c in range(K):
        m = y_cl[idx_h] == c
        if m.any():
            out["hard_weight_by_class"][c] = float(w_h[m].mean())
    for c in range(K):
        m = y_cl == c
        if m.any():
            out["noise_by_class"][c] = float(noise[m].mean())
    return out


def run(data, root, out, variants=VARIANTS, folds=(0, 1, 2, 3, 4)):
    loader = DatasetLoader(str(root / 'datasets'), 'reuters90')
    scores = loader.load_texts_and_scores()[1]
    labels = np.unique(scores)
    # Faixa (rara/média/frequente) pelos 30 rótulos de menor/maior suporte no corpus.
    # Autocontido (não depende de runs_index.csv); aproxima group_columns, que usa
    # as contagens de treino do seletor Y1. Só afeta o rótulo "rare_never" das
    # classes nunca expostas; as 18 expostas são identificadas por contagem < 5.
    support = Counter(int(s) for s in scores)
    order = sorted(labels, key=lambda c: (support[int(c)], int(c)))
    band_of = np.empty(K, dtype=object)
    band_of[order[:30]] = 'rare'
    band_of[order[30:60]] = 'mid'
    band_of[order[60:90]] = 'frequent'
    exposed = Counter()

    # Validação opcional contra os resultados persistidos (só onde o índice e os
    # dirs existirem; no pod sem resultados, a checagem roda mesmo assim).
    ref_is = ref_rb = None
    index_path = data / 'runs_index.csv'
    if index_path.exists():
        try:
            from SPURS_auditoria_Y16 import get_rows  # noqa: E402

            index = pd.read_csv(index_path)
            ref_is = get_rows(index, 'reuters90', 'Y1', 'is_cl')
            ref_rb = get_rows(index, 'reuters90', 'Y11', 'rb_spurs')
        except Exception as exc:
            print(f'  [validation disabled: {exc}]', flush=True)
            ref_is = ref_rb = None

    folds_out = []
    validation = dict(selection_ok=[], phase_ok=[], n_checked=0)
    for fold in folds:
        X_raw, y_raw, _, _, texts_raw, _ = loader.load_aligned_fold(fold, n_splits=5)
        split = split_train_val(X_raw, y_raw, texts_raw, y_raw, random_state=RANDOM_STATE)
        X_tr, y_tr, texts_tr = split["X_train"], split["y_train"], split["texts_train"]
        X5, y5, texts5, _ = maybe_upsample_for_biois(X_tr, y_tr, texts_tr, RANDOM_STATE)
        y5 = np.asarray(y5)

        # classes expostas ao vazamento (com < 5 registros no treino pós-val)
        cnt = Counter(y_tr.tolist())
        for c, n in cnt.items():
            if n < BIOIS_STRATKFOLD_SPLITS:
                exposed[int(c)] += 1

        fold_var = {}
        for name in variants:
            probas = _probe_variant(name, X5, y5, texts5)
            sel, removed = _selection_removed(probas, X5, y5)
            ph = _phases(sel, X5, y5, texts5)
            fold_var[name] = dict(removed_by_class=removed,
                                  selected_by_class=ph["selected_by_class"],
                                  total=ph["total"], per_phase=ph["per_phase"],
                                  hard_weight_by_class=ph["hard_weight_by_class"],
                                  noise_by_class=ph["noise_by_class"])

        # valida ORIG contra persistido (opcional; ignora se dirs/índice ausentes)
        if ref_is is not None:
            try:
                r = ref_is[ref_is.fold == fold].iloc[0]
                total_p = {int(k): v for k, v in json.loads(r.total_by_class).items()}
                rem_p = {int(k): v for k, v in json.loads(r.removed_by_class).items()}
                sel_ok = Counter(y5.tolist()) == Counter(total_p) and fold_var['ORIG']['removed_by_class'] == rem_p
                rb = ref_rb[ref_rb.fold == fold].iloc[0]
                pm = json.loads((root / rb.dir / 'phase_membership.json').read_text())
                ph_ok = fold_var['ORIG']['selected_by_class'] == {int(k): v for k, v in pm['selected_by_class'].items()}
                ph_ok &= fold_var['ORIG']['per_phase'] == {ph: {int(k): v for k, v in d.items()}
                                                           for ph, d in pm['per_phase_by_class'].items()}
                validation['selection_ok'].append(bool(sel_ok))
                validation['phase_ok'].append(bool(ph_ok))
                validation['n_checked'] += 1
            except Exception as exc:
                print(f'  [validation skipped, fold {fold}: {exc}]', flush=True)
                ref_is = ref_rb = None
        folds_out.append(fold_var)

    # categoria de exposição por classe (0..90, global == local)
    cat = {}
    for c in range(K):
        e = exposed[c]
        cat[c] = ('exposed_5of5' if e == 5 else 'exposed_1to4' if e > 0 else
                  'rare_never' if band_of[c] == 'rare' else band_of[c])

    # diffs por classe: cada variante vs ORIG, nas classes expostas vs demais
    diff = {}
    for name in variants[1:]:
        d = dict(changed_removed=[], changed_phase=[], changed_hard_weight=[], changed_noise=[])
        for i, fold in enumerate(folds):
            a, b = folds_out[i]['ORIG'], folds_out[i][name]
            for c in range(K):
                ca = a['removed_by_class'].get(c, 0) != b['removed_by_class'].get(c, 0)
                pa = a['per_phase'] != b['per_phase']
                hw = (a['hard_weight_by_class'][c] is None) != (b['hard_weight_by_class'][c] is None) or \
                     (a['hard_weight_by_class'][c] is not None and
                      abs(a['hard_weight_by_class'][c] - b['hard_weight_by_class'][c]) > 1e-6)
                nz = (a['noise_by_class'][c] is None) != (b['noise_by_class'][c] is None) or \
                     (a['noise_by_class'][c] is not None and
                      abs(a['noise_by_class'][c] - b['noise_by_class'][c]) > 1e-6)
                if ca:
                    d['changed_removed'].append((fold, c, cat[c]))
                if hw:
                    d['changed_hard_weight'].append((fold, c, cat[c], a['hard_weight_by_class'][c],
                                                     b['hard_weight_by_class'][c]))
                if nz:
                    d['changed_noise'].append((fold, c, cat[c]))
        diff[name] = dict(
            n_changed_removed=len(d['changed_removed']),
            n_changed_hard_weight=len(d['changed_hard_weight']),
            n_changed_noise=len(d['changed_noise']),
            changed_hard_weight=d['changed_hard_weight'],
            changed_removed_by_category=dict(Counter(x[2] for x in d['changed_removed'])),
            changed_hard_weight_by_category=dict(Counter(x[2] for x in d['changed_hard_weight'])),
            changed_noise_by_category=dict(Counter(x[2] for x in d['changed_noise'])),
        )

    result = dict(
        mode='leakfree_probe_cpu_check', dataset='reuters90',
        variants=list(variants), folds=list(folds),
        beta=BETA, theta=THETA, curriculum_beta=CBETA,
        class_categories=cat, validation=validation,
        diff_vs_orig=diff, fold_variants=folds_out,
    )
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
    ap.add_argument('--variants', type=str, default='ORIG,LEAKFREE',
                    help='variantes de CV separadas por vírgula '
                         '(ORIG,LEAKFREE,PURGED,TEXT,RESHUFFLE). ORIG é sempre a referência. '
                         'Cada variante ~= 5 LR fits (~6-8 min nos 5 folds).')
    ap.add_argument('--folds', type=str, default='0,1,2,3,4',
                    help='folds a rodar, separados por vírgula')
    args = ap.parse_args()

    names = [v.strip() for v in args.variants.split(',') if v.strip()]
    if 'ORIG' in names:
        names.remove('ORIG')
    variants = ('ORIG', *names)          # ORIG sempre primeiro (referência dos diffs)
    folds = tuple(int(f) for f in args.folds.split(',') if f.strip())
    run(args.data, args.root.resolve(), args.out, variants=variants, folds=folds)
