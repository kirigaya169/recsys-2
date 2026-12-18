"""Данные Дзена. В матрице +1 и −1 кодируют оценки 1 и 0, пропуск даёт 0."""

from array import array
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


def read_ratings(rows, item_ids):
    """Порядок строк совпадает с порядком пользователей в исходном CSV."""
    # Новые id теста остаются за границей каталога до подсчёта исключений.
    index = defaultdict(lambda: len(index))
    index.update({item: col for col, item in enumerate(item_ids)})
    columns, values, offsets = array('i'), array('b'), [0]
    for row in rows:
        ratings = json.loads(row.replace("'", '"'))
        if not set(ratings.values()) <= {0, 1}:
            raise ValueError('Ожидались бинарные оценки')
        columns.extend(map(index.__getitem__, ratings))
        values.extend(ratings.values())
        offsets.append(len(columns))
    data = np.frombuffer(values, dtype=np.int8)
    data[data == 0] = -1
    matrix = csr_matrix((data, np.frombuffer(columns, dtype=np.int32), np.array(offsets, np.int32)),
                        shape=(len(offsets) - 1, len(index)))
    matrix.sort_indices()
    return matrix


def load_data(path):
    path = Path(path).expanduser()
    csv.field_size_limit(2**26)
    with tarfile.open(path, 'r:gz') as archive:
        def table(name):
            raw = archive.extractfile('zen_dataset/' + name)
            with raw, gzip.open(raw, 'rt', encoding='utf-8', newline='') as stream:
                yield from csv.DictReader(stream)

        # Для разметки достаточно начала текста. Длинные статьи не храним целиком.
        meta = pd.DataFrame.from_records(
            ((row['itemId'], row['title'], row['content'][:700]) for row in table('item_meta.gz')),
            columns=['itemId', 'title', 'intro'])
        assert meta.itemId.is_unique
        users, test_raw = [], []

        def train_rows():
            for row in table('user_ratings.gz'):
                users.append(row['userId'])
                test_raw.append(row['testRatings'])
                yield row['trainRatings']

        train = read_ratings(train_rows(), meta.itemId)
        assert len(set(users)) == len(users) and train.shape[1] == len(meta)
    return meta, train, test_raw


def bucket(user, item, seed):
    """Детерминированный хеш пары индексов (финализатор SplitMix64)."""
    key = (user.astype(np.uint64) << 32) | item.astype(np.uint64)
    key += np.uint64(seed)
    key = (key ^ (key >> 30)) * np.uint64(0xbf58476d1ce4e5b9)
    key = (key ^ (key >> 27)) * np.uint64(0x94d049bb133111eb)
    return ((key ^ (key >> 31)) % 100).astype(np.uint8)


def split(data, seed, cuts=(60, 80)):
    """Делим только trainRatings. Знак оценки при разбиении не учитывается."""
    parts = np.empty(data.nnz, dtype=np.uint8)
    for start in range(0, data.shape[0], 2000):
        end = min(start + 2000, data.shape[0])
        sl = slice(data.indptr[start], data.indptr[end])
        user = np.repeat(np.arange(start, end), np.diff(data.indptr[start:end + 1]))
        parts[sl] = bucket(user, data.indices[sl], seed)
    pieces = []
    for lo, hi in zip((0, *cuts), (*cuts, 100)):
        x = data.copy()
        x.data[(parts < lo) | (parts >= hi)] = 0
        x.eliminate_zeros()
        pieces.append(x)
    assert sum(x.nnz for x in pieces) == data.nnz
    return pieces


def positives(ratings):
    return (ratings > 0).astype(np.float32)


def observed(ratings):
    return abs(ratings)


def describe(matrix):
    positive = np.count_nonzero(matrix.data == 1)
    return [np.count_nonzero(matrix.getnnz(axis=1)), np.count_nonzero(matrix.getnnz(axis=0)),
            matrix.nnz, matrix.nnz - positive, positive]
