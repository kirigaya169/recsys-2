"""LightGCN на двудольном графе истории, BPR на парах явных оценок."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit
from sklearn.preprocessing import normalize


def lightgcn(history, negatives, seed, dim=32, epochs=12, lr=0.06, samples=300_000):
    rng = np.random.default_rng(seed)
    users, items = history.shape
    u, i = history.nonzero()
    n_neg = negatives.getnnz(axis=1)
    available = np.flatnonzero(n_neg[u])
    du = np.maximum(1, history.getnnz(axis=1)).astype(np.float32)
    di = np.maximum(1, history.getnnz(axis=0)).astype(np.float32)
    graph = csr_matrix((1 / np.sqrt(du[u] * di[i]), (u, i)), shape=history.shape)
    reverse = graph.T.tocsr()

    def propagate(emb):
        a, b = emb[:users], emb[users:]
        a1, b1 = graph @ b, reverse @ a
        return np.vstack((a + a1 + graph @ b1, b + b1 + reverse @ a1)) / 3

    base = rng.normal(0, 0.1, size=(users + items, dim)).astype(np.float32)
    m, v = np.zeros_like(base), np.zeros_like(base)
    losses = []
    for epoch in range(1, epochs + 1):
        ids = rng.choice(available, size=samples, replace=True)
        user, pos = u[ids], i[ids]
        # К положительной паре берём одну из нулевых оценок того же пользователя.
        offset = negatives.indptr[user] + rng.integers(n_neg[user])
        neg = negatives.indices[offset]
        z = propagate(base)
        a, b = z[:users], z[users:]
        margin = np.einsum('ij,ij->i', a[user], b[pos] - b[neg])
        losses.append(float(np.logaddexp(0, -margin).mean()))
        weight = expit(-margin)
        # G содержит производные BPR по скалярным произведениям.
        grad_scores = csr_matrix((np.r_[-weight, weight], (np.tile(user, 2), np.r_[pos, neg])),
                                 shape=history.shape)
        grad_z = np.vstack((grad_scores @ b, grad_scores.T @ a))
        # Нормированная матрица смежности симметрична.
        grad = propagate(grad_z) + 0.001 * base
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad**2
        step = lr * np.sqrt(1 - 0.999**epoch) / (1 - 0.9**epoch)
        base -= step * m / (np.sqrt(v) + 1e-8)
    return normalize(propagate(base)[users:]), losses
