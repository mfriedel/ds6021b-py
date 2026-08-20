"""Python port of the ds6021b R package.

Provides the five anonymous prediction functions f1..f5. Each takes a
table W with columns ``x1`` (numeric), ``x2`` (numeric) and ``x3`` (0/1)
— a pandas DataFrame or any mapping of column name to array-like — and
returns a numpy array of predictions, one per row.

The functions are intentionally undocumented as to what kind of model
each one is: they exist to be probed from the outside.
"""

from importlib.resources import files

import numpy as np

__all__ = ["f1", "f2", "f3", "f4", "f5"]

_D = np.load(files("ds6021b").joinpath("_data/ds6021b_data.npz"))


def _cols(W, names):
    """Extract the named columns of W as an (n, len(names)) float matrix."""
    return np.column_stack([np.asarray(W[c], dtype=float) for c in names])


def f1(W):
    """Anonymous function 1: predictions for the rows of W."""
    Wm = _cols(W, _D["f1_X_cols"])
    X, y = _D["f1_X"], _D["f1_y"]
    d = ((X[None, :, :] - Wm[:, None, :]) ** 2).sum(axis=2)
    # stable sort ties on training-row index, matching the R/C++ ordering
    nn = np.argsort(d, axis=1, kind="stable")[:, :5]
    return y[nn].mean(axis=1)


def f2(W):
    """Anonymous function 2: predictions for the rows of W."""
    Wm = _cols(W, _D["f2_features"])
    m = Wm.shape[0]
    offsets = np.concatenate([[0], np.cumsum(_D["f2_n_nodes"])])
    total = np.zeros(m)
    for t in range(len(_D["f2_n_nodes"])):
        s, e = offsets[t], offsets[t + 1]
        term = _D["f2_terminal"][s:e].astype(bool)
        pred = _D["f2_prediction"][s:e]
        sv = _D["f2_split_val"][s:e]
        sf = _D["f2_split_feat"][s:e]
        lc = _D["f2_left_child"][s:e]
        rc = _D["f2_right_child"][s:e]
        node = np.zeros(m, dtype=np.int64)
        active = np.where(~term[node])[0]
        while active.size:
            nd = node[active]
            go_left = Wm[active, sf[nd]] <= sv[nd]
            node[active] = np.where(go_left, lc[nd], rc[nd])
            active = active[~term[node[active]]]
        total += pred[node]
    return total / len(_D["f2_n_nodes"])


def _rcs(x, knots):
    """Restricted cubic spline basis: (n, k-1) matrix."""
    k = len(knots)
    last, sl = knots[-1], knots[-2]
    denom = last - sl
    kd = (last - knots[0]) ** 2
    B = np.empty((len(x), k - 1))
    B[:, 0] = x
    for j in range(k - 2):
        kn = knots[j]
        c1 = (last - kn) / denom
        c2 = (sl - kn) / denom
        t1 = np.maximum(x - kn, 0.0)
        t2 = np.maximum(x - sl, 0.0)
        t3 = np.maximum(x - last, 0.0)
        B[:, j + 1] = (t1 * t1 * t1 - c1 * t2 * t2 * t2 + c2 * t3 * t3 * t3) / kd
    return B


def _design(W, knots1, knots2, col_idx):
    """Design matrix [B1 | B2 | x3 | B1*B2 | B1*x3 | B2*x3][:, col_idx]."""
    x1 = np.asarray(W["x1"], dtype=float)
    x2 = np.asarray(W["x2"], dtype=float)
    x3 = np.asarray(W["x3"], dtype=float)
    B1 = _rcs(x1, knots1)
    B2 = _rcs(x2, knots2)
    V = np.column_stack([
        B1,
        B2,
        x3,
        (B1[:, :, None] * B2[:, None, :]).reshape(len(x1), -1),
        B1 * x3[:, None],
        B2 * x3[:, None],
    ])
    return V[:, col_idx]


def f3(W):
    """Anonymous function 3: predictions for the rows of W."""
    X = _design(W, _D["f3_knots_x1"], _D["f3_knots_x2"], _D["f3_col_idx"])
    lp = X @ _D["f3_beta"]
    yu, alphas = _D["f3_yunique"], _D["f3_alphas"]
    probs = 1.0 / (1.0 + np.exp(-(alphas[None, :] + lp[:, None])))
    return yu[0] + probs @ np.diff(yu)


def f4(W):
    """Anonymous function 4: predictions for the rows of W."""
    X = _design(W, _D["f4_knots_x1"], _D["f4_knots_x2"], _D["f4_col_idx"])
    return _D["f4_intercept"][0] + X @ _D["f4_beta"]


def f5(W):
    """Anonymous function 5: predictions for the rows of W."""
    Wm = _cols(W, _D["f5_cols"])
    p = int(_D["f5_n_input"])
    h = int(_D["f5_n_hidden"])
    Z = (Wm - _D["f5_center"]) / _D["f5_scale"]
    wts = _D["f5_wts"]
    W1 = wts[: h * (p + 1)].reshape(h, p + 1)
    b2_v = wts[h * (p + 1):]
    hidden = 1.0 / (1.0 + np.exp(-(Z @ W1[:, 1:].T + W1[:, 0])))
    return b2_v[0] + hidden @ b2_v[1:]
