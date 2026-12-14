"""The fixed ItemCF scorer used in the course experiments."""
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch


# Frozen before validation. Recent items contribute more, up to 50 as in BSARec.
USER_CAP = 5.0
SHRINK = 5.0
GAIN = 20.0
KEYS = ["index", "user_id", "target_id"]


def graph(train, n_items):
    """Construct a sparse, symmetric, shrunk cosine of weighted item columns."""
    pairs = train[["user_id", "item_id"]].drop_duplicates()
    rows, ids = pd.factorize(pairs.user_id, sort=True)
    items = pairs.item_id.to_numpy()
    if not len(ids) or not np.all((items > 0) & (items < n_items)):
        raise ValueError("Empty train or invalid training IDs")
    degree = np.bincount(rows)
    weights = np.minimum(1., USER_CAP / degree)
    x = sp.csr_matrix((np.sqrt(weights[rows]), (rows, items)), shape=(len(ids), n_items))
    gram = (x.T @ x).tocoo()
    norm = np.sqrt(gram.diagonal())
    gram.data /= norm[gram.row] * norm[gram.col] + SHRINK
    sim = gram.tocsr()
    sim.setdiag(0)
    sim.eliminate_zeros()
    sim.sort_indices()
    return sim


def history_scores(sim, items, lengths):
    """Use only real prefix items. No access to a validation label or its time."""
    row, col = np.nonzero(np.arange(items.shape[1])[None, :] < lengths[:, None])
    ids = items[row, col]
    if not np.all((ids > 0) & (ids < sim.shape[0])):
        raise ValueError("Invalid prefix IDs")
    recency = 1. / np.sqrt(lengths[row] - col)
    prefix = sp.csr_matrix((recency, (row, ids)), shape=(len(items), sim.shape[0]))
    return (prefix @ sim).toarray()


def combine(scores, neighborhood, gain=GAIN):
    return scores + torch.log1p(gain * neighborhood)
