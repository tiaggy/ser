"""Metrics: confusion matrix, UAR and the other measures, bootstrap over speakers."""
import numpy as np

from .settings import BOOT_B, BOOT_SEED


def conf(y, p):
    return np.bincount(np.asarray(y) * 6 + np.asarray(p), minlength=36).reshape(6, 6)


def metrics_from_conf(C):
    rs, cs, tp = C.sum(1), C.sum(0), np.diag(C).astype(float)
    rec = np.divide(tp, rs, out=np.zeros(6), where=rs > 0)
    prec = np.divide(tp, cs, out=np.zeros(6), where=cs > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(6), where=(prec + rec) > 0)
    pr = rs > 0
    return dict(acc=float(tp.sum() / max(C.sum(), 1)), uar=float(rec[pr].mean()), macro_p=float(prec[pr].mean()),
                macro_r=float(rec[pr].mean()), macro_f1=float(f1[pr].mean()))


def uar(y, p):
    return metrics_from_conf(conf(y, p))["uar"]


def boot_uar(confs, B=BOOT_B, seed=BOOT_SEED):
    S = confs[0].shape[0]
    rng = np.random.default_rng(seed)
    W = np.stack([np.bincount(rng.integers(0, S, S), minlength=S) for _ in range(B)]).astype(np.float64)
    out = []
    for C in confs:
        Cb = np.einsum("bs,sij->bij", W, C.astype(np.float64))
        rs = Cb.sum(2)
        tp = np.diagonal(Cb, axis1=1, axis2=2)
        out.append(np.nanmean(np.where(rs > 0, tp / np.maximum(rs, 1e-12), np.nan), axis=1))
    return out


def spk_conf(y, p, spk_idx, n_spk):
    C = np.zeros((n_spk, 6, 6))
    np.add.at(C, (spk_idx, y, p), 1)
    return C
