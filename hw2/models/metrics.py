"""Метрики для списков пользователей и для групп (пользователь, опора)."""

import numpy as np
import pandas as pd

from .data import positives, observed


def targets(events, known):
    """В знаменателе остаются все новые цели, включая холодные статьи."""
    all_pos = positives(events)
    in_catalog = all_pos[:, :known.shape[1]]
    seen = in_catalog.multiply(observed(known))
    new = in_catalog - seen
    new.eliminate_zeros()
    has_anchor = positives(known).getnnz(axis=1) > 0
    truth = new.multiply(has_anchor[:, None]).tocsr()
    truth.eliminate_zeros()
    n_events = all_pos.getnnz(axis=1)
    n_new = new.getnnz(axis=1)
    n_truth = truth.getnnz(axis=1)
    audit = pd.Series({
        'Всего пользователей': known.shape[0],
        'Без единиц': (n_events == 0).sum(),
        'Без новых целей в каталоге': ((n_events > 0) & (n_new == 0)).sum(),
        'С новой целью, без опоры': ((n_new > 0) & ~has_anchor).sum(),
        'Исключено пользователей': (n_truth == 0).sum(),
        'В оценке': (n_truth > 0).sum(),
        'Исходных целей': all_pos.nnz,
        'Вне каталога': all_pos.nnz - in_catalog.nnz,
        'Уже оценены': seen.nnz,
        'У пользователей без опоры': new.nnz - truth.nnz,
        'Исключено целей': all_pos.nnz - truth.nnz,
        'Допустимых целей': truth.nnz,
        'Уникальных статей среди целей': np.count_nonzero(truth.getnnz(axis=0)),
    })
    return truth, audit


def user_metrics(predictions, truth, k=10):
    """Один голос на пользователя. Пропуски в выдаче обозначены через -1."""
    n_pos = truth.getnnz(axis=1)
    users = np.flatnonzero(n_pos)
    top = predictions[users, :k]
    assert top.shape == (len(users), k) and len(users) > 0
    hits = truth[users[:, None], top.clip(min=0)].toarray() * (top >= 0)
    weights = 1 / np.log2(np.arange(k) + 2)
    ideal = weights.cumsum()[np.minimum(n_pos[users], k) - 1]
    return pd.DataFrame({
        f'NDCG@{k}': (hits @ weights) / ideal,
        f'Recall@{k}': hits.sum(axis=1) / n_pos[users],
    }, index=users)


def group_ndcg(rows, k=10):
    """Оба порядка оцениваются на одних и тех же размеченных тройках."""
    group = rows.groupby(['user', 'anchor'], sort=False).ngroup().to_numpy()
    y = rows.rating.to_numpy()
    positives = np.bincount(group, weights=y).astype(int)
    has_hit = positives[group] > 0
    sizes = np.bincount(group)
    excluded = int((positives == 0).sum())
    # Группы без единиц не имеют идеального DCG и не участвуют в сортировке.
    g = group[has_hit]
    y = y[has_hit]
    item = rows.item.to_numpy()[has_hit]
    discount = 1 / np.log2(np.arange(k) + 2)
    ideal = np.r_[0, discount.cumsum()][positives.clip(max=k)]
    selected_sizes = np.bincount(g, minlength=len(sizes))
    starts = selected_sizes.cumsum() - selected_sizes
    scores = {}
    for key in ['relevance', 'attraction']:
        order = np.lexsort((item, -rows[key].to_numpy()[has_hit], g))
        group_sorted = g[order]
        rank = np.arange(len(g)) - starts[group_sorted]
        keep = rank < k
        dcg = np.bincount(group_sorted[keep], weights=y[order[keep]] * discount[rank[keep]],
                          minlength=len(sizes))
        scores[key] = dcg / np.maximum(ideal, 1)
    result = []
    valid = positives > 0
    mixed = valid & (positives < sizes)
    for name, mask in [('Есть единица', valid), ('Есть и 0, и 1', mixed)]:
        result.append([name, mask.sum(), sizes[mask].sum(),
                       *(values[mask].mean() for values in scores.values())])
    return excluded, pd.DataFrame(result, columns=['Группы', 'Число групп', 'Оценок',
                                         'Релевантность', 'Аттрактивность']).set_index('Группы')
