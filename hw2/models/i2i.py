"""Соседи по совместным взаимодействиям и модель тематической связи."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer

from .data import bucket

REL_FEATURES = ['prefix', 'gcn', 'cosine', 'common', 'anchor_pop', 'item_pop']


def top_indices(scores, ids, k):
    """При равном балле выше ставим меньший id, в том числе на границе top-k."""
    if len(ids) <= k:
        chosen = np.arange(len(ids))
    else:
        cutoff = np.partition(scores, -k)[-k]
        high = np.flatnonzero(scores > cutoff)
        ties = np.flatnonzero(scores == cutoff)
        chosen = np.r_[high, ties[np.argsort(ids[ties])[:k - len(high)]]]
    return chosen[np.lexsort((ids[chosen], -scores[chosen]))]


def neighbors(history, limit, shrink, block=512):
    """В памяти одновременно только блок строк матрицы HᵀH."""
    freq = history.getnnz(axis=0).astype(np.float32)
    norm = np.sqrt(freq + shrink)
    transposed = history.T.tocsr()
    parts = []
    for start in range(0, history.shape[1], block):
        co = transposed[start:start + block] @ history
        rows = []
        for offset, (left, right) in enumerate(zip(co.indptr[:-1], co.indptr[1:])):
            anchor = start + offset
            item, count = co.indices[left:right], co.data[left:right]
            mask = item != anchor
            item, count = item[mask], count[mask]
            if not len(item):
                continue
            cosine = count / (norm[anchor] * norm[item])
            pick = top_indices(cosine, item, limit)
            rows.append((np.full(len(pick), anchor, np.int32), item[pick], count[pick], cosine[pick]))
        if rows:
            parts.append(tuple(map(np.concatenate, zip(*rows))))
    a, b, common, cosine = map(np.concatenate, zip(*parts))
    return pd.DataFrame(dict(anchor=a, item=b, common=common, cosine=cosine,
                             anchor_pop=freq[a], item_pop=freq[b]))


def pair_cosine(matrix, anchor, item, batch=100_000):
    out = np.empty(len(anchor), np.float32)
    for start in range(0, len(out), batch):
        sl = slice(start, start + batch)
        left, right = matrix[anchor[sl]], matrix[item[sl]]
        if isinstance(matrix, np.ndarray):
            out[sl] = np.einsum('ij,ij->i', left, right)
        else:
            out[sl] = np.asarray(left.multiply(right).sum(axis=1)).ravel()
    return out


def add_features(pairs, meta, embedding, seed, title_cut=0.16, intro_cut=0.12):
    a, b = pairs.anchor.to_numpy(), pairs.item.to_numpy()
    pairs['gcn'] = pair_cosine(embedding, a, b)

    def text_similarity(texts, pattern):
        tfidf = TfidfVectorizer(token_pattern=pattern, min_df=2, max_df=0.05, dtype=np.float32)
        return pair_cosine(tfidf.fit_transform(texts).tocsr(), a, b, batch=25_000)

    # Сходство по целым словам используется только для разметки.
    words = r'(?u)\b[^\W\d_]{3,}\b'
    title = text_similarity(meta.title, words)
    intro = text_similarity(meta.intro, words)
    pairs['related'] = (title >= title_cut) | (intro >= intro_cut)
    pairs['prefix'] = text_similarity(meta.title, r'(?u)\b([а-яёa-z]{4})[а-яёa-z]*\b')
    # Обе ориентации пары попадают в одну выборку.
    pairs['holdout'] = bucket(np.minimum(a, b), np.maximum(a, b), seed) < 20


def fit_relevance(pairs, seed, train_size=350_000, drop=0.4):
    rng = np.random.default_rng(seed)
    pool = np.flatnonzero(~pairs.holdout.to_numpy())
    sample = rng.choice(pool, size=min(train_size, len(pool)), replace=False)
    train = pairs.iloc[sample]
    model = HistGradientBoostingClassifier(max_iter=70, max_leaf_nodes=15, learning_rate=0.1,
                                           early_stopping=False, random_state=seed)
    model.fit(train[REL_FEATURES], train.related)
    pairs['relevance'] = predict(model, pairs, REL_FEATURES)
    threshold = np.quantile(pairs.relevance.to_numpy()[pool], drop)
    pairs['keep'] = pairs.relevance >= threshold
    return model, threshold


def predict(model, frame, features, batch=250_000):
    return np.concatenate([
        model.predict_proba(frame.iloc[i:i + batch][features])[:, 1].astype(np.float32)
        for i in range(0, len(frame), batch)
    ])
