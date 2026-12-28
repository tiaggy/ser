"""Evaluation of the stored models on a condition (clean, noise, RAVDESS) without retraining."""
import numpy as np
import torch

from . import data
from .data import idx_of, ycg
from .features import POOL_PARTS, cnn_tensors, meanstd, mfcc, pooled_feat, wavlm_pass, wavlm_stats
from .models import FrameHead, SeqNet
from .results import OOF, SPEC, STORE, record
from .runtime import DEV, log
from .settings import SEEDS
from .training import predict_linear, predict_net, predict_wsum


def softmax_np(z):
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def predict_stored(spec, st, Fc, idx):
    kind = spec["kind"]
    if kind == "mfcc_linear":
        return predict_linear(st["h"], meanstd(Fc)[idx][:, None, :])[:, 0]
    if kind == "mfcc_svm":
        return softmax_np(st["m"].decision_function((meanstd(Fc)[idx].astype(np.float64) - st["mu"]) / st["sd"]))
    if kind == "mfcc_seq":
        model = SeqNet(spec["arch"], spec["pool"]).to(DEV)
        model.load_state_dict(st["state"])
        X, L = cnn_tensors(Fc, idx, st["mu"], st["sd"])
        return predict_net(model, len(idx), lambda b: (X[b, :, :int(L[b].max())], L[b]))
    if kind == "wavlm_lin":
        l = st["l"]
        return predict_linear(st["h"], Fc[idx][:, l:l + 1])[:, 0]
    if kind == "wavlm_wsum":
        return predict_wsum(st["h"], Fc[idx])
    if kind == "wavlm_frame":
        fr = Fc[st["l"]]
        model = FrameHead(fr.X.shape[1], spec["pool"]).to(DEV)
        model.load_state_dict(st["state"])
        it = torch.from_numpy(np.asarray(idx)).long().to(DEV)
        return predict_net(model, len(idx), lambda b: fr.batch(it[b], st["mu"], st["sd"]))
    raise ValueError(kind)


def eval_with(cfg, cond, Fc):
    spec = SPEC[cfg]
    for f, fd in enumerate(data.FOLDS):
        y, gen, te = ycg(cond, fd)
        for seed in SEEDS:
            record(cfg, cond, f, seed, y, predict_stored(spec, STORE[cfg][(f, seed)], Fc, idx_of(cond, fd)), gen, te)


def provide(spec, cond):
    """Features of one condition for a stored configuration (MFCC, pooled WavLM statistics or WavLM frames)."""
    kind, norm = spec["kind"], spec["norm"]
    if kind.startswith("mfcc"):
        return mfcc(norm, cond)
    if kind in ("wavlm_lin", "wavlm_wsum"):
        st = wavlm_stats(spec["key"], cond, "X" in POOL_PARTS[spec["pool"]])
        return pooled_feat(st, spec["pool"])
    if kind == "wavlm_frame":
        fr = wavlm_pass(spec["key"], cond, spec["layers"])[1]
        return fr
    raise ValueError(kind)


def eval_stored(cfg, conds):
    for c in conds:
        if c == "clean" and (cfg, c) in OOF:
            continue
        Fc = provide(SPEC[cfg], c)
        eval_with(cfg, c, Fc)
        del Fc
        torch.cuda.empty_cache()
        log(f"  {cfg} evaluated on {c}")
