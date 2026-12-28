"""Results of a run: what every configuration is, its stored models, its predictions and its metrics."""
import numpy as np

from . import data
from .metrics import conf, metrics_from_conf, uar
from .settings import N_FOLDS, SEEDS

# RUNS: metrics of one (config, condition, fold, seed); OOF, RAVP: class probabilities per clip, summed over seeds;
# LAYERS: UAR of every layer; CHOSEN: layer chosen per fold and seed; EPOCHS: epochs trained
RUNS, OOF, RAVP, LAYERS, CHOSEN, EPOCHS = [], {}, {}, {}, {}, {}
# per config: validation UAR, chosen hyperparameters, parameter count, step, specification, stored models,
# description, learned layer weights
VAL, HP, PARAMS, STAGE, SPEC, STORE, DESC, WSUM_W = {}, {}, {}, {}, {}, {}, {}, {}
FRAME_LAYERS = {}    # E2 learned heads: WavLM key -> layer used in each fold
FINAL = {}           # "mfcc" / "wavlm" -> finalist config


def register(cfg, stage, spec, desc):
    STAGE[cfg], SPEC[cfg], DESC[cfg], STORE[cfg] = stage, spec, desc, {}
    VAL.pop(cfg, None)
    EPOCHS.pop(cfg, None)


def note(cfg, val, ep=None):
    VAL.setdefault(cfg, []).append(float(val))
    if ep is not None:
        EPOCHS.setdefault(cfg, []).append(int(ep))


def record(cfg, cond, fold, seed, y, P, gen, te_idx, layer=None):
    p = P.argmax(1)
    m = metrics_from_conf(conf(y, p))
    for g_ in ("F", "M"):
        s = gen == g_
        m["uar_" + g_] = uar(y[s], p[s]) if s.any() else float("nan")
    RUNS.append(dict(cfg=cfg, cond=cond, fold=fold, seed=seed, layer=layer, **m))
    if cond == "ravdess":
        RAVP.setdefault(cfg, np.zeros((len(data.RAV), 6)))
        RAVP[cfg] += P / (len(SEEDS) * N_FOLDS)
    else:
        OOF.setdefault((cfg, cond), np.zeros((len(data.ITEMS), 6)))
        OOF[(cfg, cond)][te_idx] += P / len(SEEDS)


def val_mean(cfg):
    v = VAL.get(cfg)
    return float(np.mean(v)) if v else float("nan")


def pc(x):
    return "n/a" if x is None or not np.isfinite(x) else f"{100 * x:.2f}"
