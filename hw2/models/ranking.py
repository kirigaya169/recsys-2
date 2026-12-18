"""Обучение на тройках (пользователь, опора, кандидат) и сборка выдачи."""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.ensemble import HistGradientBoostingClassifier

from .data import positives, observed
from .i2i import REL_FEATURES, predict, top_indices

ATTR_FEATURES = [*REL_FEATURES, 'relevance', 'item_rate', 'pair_rate', 'pair_count']


def rated_edges(lists, likes, labels, batch=128):
    """Пересечение списков опор с оценёнными статьями. Пропуски не размечаем."""
    assert lists.anchor.is_monotonic_increasing
    anchors = lists.anchor.to_numpy()
    items = lists.item.to_numpy()
    offsets = np.searchsorted(anchors, np.arange(likes.shape[1] + 1)).astype(np.int32)
    for start in range(0, likes.shape[0], batch):
        sl = slice(start, start + batch)
        user, anchor = likes[sl].nonzero()
        lengths = offsets[anchor + 1] - offsets[anchor]
        # Раскрываем только те списки, у которых есть опора в истории пользователя.
        group = np.repeat(np.arange(len(anchor), dtype=np.int32), lengths)
        first = lengths.cumsum(dtype=np.int32) - lengths
        edge = offsets[anchor[group]] + np.arange(len(group), dtype=np.int32) - first[group]
        # Плотный блок на 128 пользователей занимает около 13 МБ.
        values = labels[sl].toarray()[user[group], items[edge]]
        rated = values != 0
        yield user[group[rated]] + start, edge[rated], (values[rated] > 0).astype(np.int8)


def add_rates(lists, history, prior=20):
    """Доля единиц у статьи и среди пользователей с положительной оценкой опоры."""
    likes = positives(history)
    rated = history.getnnz(axis=0).astype(np.float32)
    base_rate = likes.nnz / history.nnz
    rates = (likes.getnnz(axis=0) + prior * base_rate) / (rated + prior)
    counts = np.zeros(len(lists), np.int32)
    for _, edge, _ in rated_edges(lists, likes, history):
        np.add.at(counts, edge, 1)
    assert (counts >= lists.common.to_numpy()).all()
    lists['item_rate'] = rates[lists.item.to_numpy()].astype(np.float32)
    lists['pair_count'] = counts.astype(np.float32)
    lists['pair_rate'] = (lists.common + prior * lists.item_rate) / (lists.pair_count + prior)


def examples(lists, likes, labels):
    chunks = rated_edges(lists, likes, labels)
    user, edge, rating = map(np.concatenate, zip(*chunks))
    return pd.DataFrame(dict(user=user, anchor=lists.anchor.to_numpy()[edge],
                             item=lists.item.to_numpy()[edge], edge=edge, rating=rating))


def fit_attraction(lists, train, seed):
    """Логистическая функция потерь на исходных нулях и единицах."""
    model = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, max_leaf_nodes=15,
                                           l2_regularization=1.0, early_stopping=False,
                                           random_state=seed)
    x = lists[ATTR_FEATURES].iloc[train.edge.to_numpy()]
    model.fit(x, train.rating)
    lists['attraction'] = predict(model, lists, ATTR_FEATURES)
    return model


def recommend(lists, known, score, k, batch=512):
    """Суммируем баллы всех опор для каждой статьи, затем убираем все оценённые статьи."""
    n_users, n_items = known.shape
    likes = positives(known)
    weights = csr_matrix((lists[score], (lists.anchor, lists.item)), shape=(n_items, n_items))
    result = np.full((n_users, k), -1, dtype=np.int32)
    for start in range(0, n_users, batch):
        seen = observed(known[start:start + batch])
        scores = likes[start:start + batch] @ weights
        scores = scores - scores.multiply(seen)
        scores.eliminate_zeros()
        for row, (left, right) in enumerate(zip(scores.indptr[:-1], scores.indptr[1:])):
            ids = scores.indices[left:right]
            pick = top_indices(scores.data[left:right], ids, k)
            result[start + row, :len(pick)] = ids[pick]
    return result


def popular(known, k):
    order = np.argsort(-positives(known).getnnz(axis=0), kind='stable')
    result = np.empty((known.shape[0], k), np.int32)
    for u, (i, j) in enumerate(zip(known.indptr[:-1], known.indptr[1:])):
        pool = order[:k + j - i]
        result[u] = pool[~np.isin(pool, known.indices[i:j], assume_unique=True)][:k]
    return result


def complete(top, fallback):
    """Дополняем только короткие выдачи, сохраняя порядок и уникальность."""
    out = top.copy()
    short = np.flatnonzero(top[:, -1] < 0)
    for user in short:
        present = top[user][top[user] >= 0]
        extra = fallback[user][~np.isin(fallback[user], present)]
        out[user] = np.r_[present, extra][:top.shape[1]]
    return out, len(short)
