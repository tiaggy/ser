"""The experiments: training of every configuration and the steps E0, E1, E2 and E3."""
import os
import time
import traceback

import numpy as np
import torch

from . import data
from .evaluation import eval_stored, eval_with
from .features import ENCODERS, cnn_tensors, meanstd, mfcc, pooled_feat, seq_stats, wavlm_feats, wavlm_pass
from .metrics import uar
from .models import FrameHead, SeqNet, nparams
from .results import (CHOSEN, FINAL, FRAME_LAYERS, HP, LAYERS, PARAMS, SPEC, STAGE, STORE, WSUM_W, note, pc, register,
                      val_mean)
from .runtime import DEV, INFO, T0, log
from .settings import (ARCH_TEXT, E0_MODELS, E1_POOLS, E2_LEARNED, E2_MODES, EVAL_CONDS, FRAME_ATT_HIDDEN, N_FOLDS,
                       POOL_TEXT, SEEDS, SEQ, SVM_C, SVM_GAMMA, TIME_BUDGET_S, WARMUP_EPOCHS)
from .svm import fit_svm
from .training import cpu_state, fit_lr_seeds, fit_net, predict_linear, predict_net, train_linear, train_wsum

# ----------------------------------------------------------------------------- MFCC models


def run_mfcc_linear(norm, stage):
    cfg = "mfcc/linear/meanstd"
    register(cfg, stage, dict(kind="mfcc_linear", norm=norm, arch="linear", pool="meanstd"),
             f"{ARCH_TEXT['linear']}; {norm} normalisation")
    d = mfcc(norm, "clean")
    X = meanstd(d)[:, None, :]
    for f, fd in enumerate(data.FOLDS):
        for seed in SEEDS:
            h = train_linear(X[fd["tr"]], data.Y[fd["tr"]], X[fd["va"]], data.Y[fd["va"]], seed)
            note(cfg, h["best_val"][0], h["epochs"])
            STORE[cfg][(f, seed)] = dict(h=h)
    PARAMS[cfg] = X.shape[2] * 6 + 6
    eval_with(cfg, "clean", d)
    return cfg


def run_mfcc_svm(norm, stage):
    from joblib import Parallel, delayed
    cfg = "mfcc/svm/meanstd"
    register(cfg, stage, dict(kind="mfcc_svm", norm=norm, arch="svm", pool="meanstd"), f"{ARCH_TEXT['svm']}; {norm} normalisation")
    d = mfcc(norm, "clean")
    X = meanstd(d).astype(np.float64)
    nj = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))
    HP[cfg], nsv = [], []
    for f, fd in enumerate(data.FOLDS):
        Xtr = X[fd["tr"]]
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-5
        grid = [(C, g) for C in SVM_C for g in SVM_GAMMA]
        fits = Parallel(n_jobs=nj)(delayed(fit_svm)((Xtr - mu) / sd, data.Y[fd["tr"]], C, g) for C, g in grid)
        vals = [uar(data.Y[fd["va"]], m.predict((X[fd["va"]] - mu) / sd)) for m in fits]
        k = int(np.argmax(vals))
        HP[cfg].append(f"C {grid[k][0]:g}, gamma {grid[k][1]:g}")
        nsv.append(int(fits[k].n_support_.sum()))
        for seed in SEEDS:  # deterministic: the same model stands for every seed
            note(cfg, vals[k])
            STORE[cfg][(f, seed)] = dict(m=fits[k], mu=mu, sd=sd)
        log(f"  {cfg} fold {f + 1}/{N_FOLDS} done ({HP[cfg][-1]})")
    PARAMS[cfg] = f"{np.mean(nsv):.0f} SV"
    eval_with(cfg, "clean", d)
    return cfg


def run_mfcc_seq(arch, pool, norm, stage):
    cfg = f"mfcc/{arch}/{pool}"
    register(cfg, stage, dict(kind="mfcc_seq", norm=norm, arch=arch, pool=pool),
             f"{ARCH_TEXT[arch]}; pooling: {POOL_TEXT[pool]}; {norm} normalisation")
    d = mfcc(norm, "clean")
    HP[cfg] = []
    for f, fd in enumerate(data.FOLDS):
        tr, va = fd["tr"], fd["va"]
        mu, sd = seq_stats(d, tr)
        Xt, Lt = cnn_tensors(d, tr, mu, sd)
        Xv, Lv = cnn_tensors(d, va, mu, sd)
        yt = torch.from_numpy(data.Y[tr]).long().to(DEV)

        def train(seed, lr):
            return fit_net(lambda: SeqNet(arch, pool), lambda b: (Xt[b, :, :int(Lt[b].max())], Lt[b]), len(tr), yt,
                           lambda m: predict_net(m, len(va), lambda b: (Xv[b, :, :int(Lv[b].max())], Lv[b])),
                           data.Y[va], seed, lr, WARMUP_EPOCHS.get(arch, 0))

        lr, runs = fit_lr_seeds(train)
        HP[cfg].append(f"lr {lr:g}")
        for seed, model, bv, ep in runs:
            PARAMS[cfg] = nparams(model)
            note(cfg, bv, ep)
            STORE[cfg][(f, seed)] = dict(state=cpu_state(model), mu=mu, sd=sd)
        del Xt, Xv, runs
        torch.cuda.empty_cache()
        log(f"  {cfg} fold {f + 1}/{N_FOLDS} done (lr {lr:g})")
    eval_with(cfg, "clean", d)
    return cfg


def run_mfcc(arch, pool, norm, stage):
    if arch == "linear":
        return run_mfcc_linear(norm, stage)
    if arch == "svm":
        return run_mfcc_svm(norm, stage)
    return run_mfcc_seq(arch, pool, norm, stage)


# ----------------------------------------------------------------------------- WavLM heads


def run_wavlm_free(key, pool, X, modes, norm, stage):
    """Linear heads on pooled frame statistics. One train_linear call gives a head for every layer (last, valbest);
    wsum is a separate head on a learned weighted sum of the layers."""
    L = X.shape[1]
    cfg = {m: f"{key}/{m}/{pool}" for m in modes}
    dim = X.shape[2]
    for m in modes:
        kind = "wavlm_wsum" if m == "wsum" else "wavlm_lin"
        lay = {"last": "final layer", "valbest": "layer with the best validation UAR (per fold and seed)",
               "wsum": "learned softmax-weighted sum of all layers"}[m]
        register(cfg[m], stage, dict(kind=kind, norm=norm, key=key, pool=pool, mode=m),
                 f"frozen {key}, {lay}; pooling: {POOL_TEXT[pool]}; linear head; {norm} normalisation")
        PARAMS[cfg[m]] = dim * 6 + 6 + (L if m == "wsum" else 0)
        CHOSEN[cfg[m]] = []
    if "wsum" in modes:
        WSUM_W[cfg["wsum"]] = []
    need_lin = any(m in modes for m in ("last", "valbest"))
    if need_lin and norm == "global":
        LAYERS[(key, pool)] = []
    for f, fd in enumerate(data.FOLDS):
        for seed in SEEDS:
            if need_lin:
                h = train_linear(X[fd["tr"]], data.Y[fd["tr"]], X[fd["va"]], data.Y[fd["va"]], seed)
                sel = {"last": L - 1, "valbest": int(np.argmax(h["best_val"]))}
                for m in ("last", "valbest"):
                    if m in modes:
                        l = sel[m]
                        note(cfg[m], h["best_val"][l], h["epochs"])
                        CHOSEN[cfg[m]].append((f, seed, l))
                        STORE[cfg[m]][(f, seed)] = dict(l=l, h=dict(mu=h["mu"][:, l:l + 1], sd=h["sd"][:, l:l + 1],
                                                                    W=h["W"][l:l + 1].clone(), b=h["b"][l:l + 1].clone()))
                if (key, pool) in LAYERS and norm == "global":
                    P = predict_linear(h, X[fd["te"]])
                    LAYERS[(key, pool)].append(dict(fold=f, seed=seed, val=h["best_val"].tolist(),
                                                    test=[uar(data.Y[fd["te"]], P[:, l].argmax(1)) for l in range(L)]))
                del h
            if "wsum" in modes:
                hw = train_wsum(X[fd["tr"]], data.Y[fd["tr"]], X[fd["va"]], data.Y[fd["va"]], seed)
                note(cfg["wsum"], hw["best_val"], hw["epochs"])
                WSUM_W[cfg["wsum"]].append(torch.softmax(hw["a"], 0).cpu().numpy().tolist())
                STORE[cfg["wsum"]][(f, seed)] = dict(h=hw)
        torch.cuda.empty_cache()
        log(f"  {key}/{pool} ({', '.join(modes)}) fold {f + 1}/{N_FOLDS} done")
    for m in modes:
        eval_with(cfg[m], "clean", X)
    return list(cfg.values())


def run_wavlm_frames(key, pool, frames, layer_of_fold, norm, stage):
    cfg = f"{key}/valbest/{pool}"
    register(cfg, stage, dict(kind="wavlm_frame", norm=norm, key=key, pool=pool, mode="valbest",
                              layers=sorted(set(layer_of_fold))),
             f"frozen {key}, frames of the layer chosen on validation in each fold (by the [mean, std] linear head); "
             f"learned pooling: {POOL_TEXT[pool]} (attention bottleneck {FRAME_ATT_HIDDEN}); dropout {SEQ['dropout']}; "
             f"linear head; {norm} normalisation")
    HP[cfg] = []
    for f, fd in enumerate(data.FOLDS):
        tr, va = fd["tr"], fd["va"]
        l = layer_of_fold[f]
        fr = frames[l]
        mu, sd = fr.stats(tr)
        tr_t = torch.from_numpy(tr).long().to(DEV)
        va_t = torch.from_numpy(va).long().to(DEV)
        yt = torch.from_numpy(data.Y[tr]).long().to(DEV)

        def train(seed, lr):
            return fit_net(lambda: FrameHead(fr.X.shape[1], pool), lambda b: fr.batch(tr_t[b], mu, sd), len(tr), yt,
                           lambda m: predict_net(m, len(va), lambda b: fr.batch(va_t[b], mu, sd)), data.Y[va], seed, lr)

        lr, runs = fit_lr_seeds(train)
        HP[cfg].append(f"layer {l}, lr {lr:g}")
        for seed, model, bv, ep in runs:
            PARAMS[cfg] = nparams(model)
            note(cfg, bv, ep)
            STORE[cfg][(f, seed)] = dict(state=cpu_state(model), mu=mu, sd=sd, l=l)
        del runs
        torch.cuda.empty_cache()
        log(f"  {cfg} fold {f + 1}/{N_FOLDS} done (layer {l}, lr {lr:g})")
    eval_with(cfg, "clean", frames)
    return cfg


def layer_per_fold(cfg):
    """Layer for the learned-pooling heads in each fold: majority over seeds of the layer chosen on that fold's
    validation speakers by the [mean, std] linear head (ties -> seed 0). Other folds' choices are never used."""
    out = []
    for f in range(N_FOLDS):
        ls = [l for ff, s, l in CHOSEN[cfg] if ff == f]
        vals, cnt = np.unique(ls, return_counts=True)
        top = vals[cnt == cnt.max()]
        out.append(int(ls[0]) if ls[0] in top else int(top[0]))
    return out


# ----------------------------------------------------------------------------- steps


def guarded(name, fn):
    if time.time() - T0 > TIME_BUDGET_S:
        msg = f"{name}: skipped - time budget of {TIME_BUDGET_S / 3600:.1f} h used up (set SER_BUDGET_H to change)"
        log(msg)
        INFO["errors"].append(msg)
        return None
    t = time.time()
    try:
        log(f"=== {name}")
        r = fn()
        INFO["timing"][name] = time.time() - t
        return r
    except Exception:
        tb = traceback.format_exc()
        log(f"FAILED {name}:\n{tb}")
        INFO["errors"].append(f"{name}:\n{tb}")
        torch.cuda.empty_cache()
        return None


def step_e0():
    for arch, pool in E0_MODELS:
        guarded(f"E0 mfcc/{arch}", lambda a=arch, p=pool: run_mfcc(a, p, "global", "E0"))


def e0_seq_winner():
    c = [k for k in SPEC if STAGE[k] == "E0" and SPEC[k]["kind"] == "mfcc_seq"]
    return max(c, key=val_mean) if c else None


def step_e1():
    win = e0_seq_winner()
    if win is None:
        raise RuntimeError("no E0 sequence model finished")
    arch, ref = SPEC[win]["arch"], SPEC[win]["pool"]
    FINAL["e1_arch"], FINAL["e1_ref"] = arch, win
    log(f"E1: best E0 sequence model on validation = {win}")
    for pool in E1_POOLS:
        if pool == ref or (pool == "last" and arch not in ("bilstm", "cnn_bilstm")):
            continue
        guarded(f"E1 mfcc/{arch}/{pool}", lambda p=pool: run_mfcc_seq(arch, p, "global", "E1"))


def step_e2(key):
    t = time.time()
    M, S = wavlm_feats(key, "clean")
    st = dict(M=M, S=S)
    for pool in ("mean", "std", "meanstd"):
        guarded(f"E2 {key}/{pool}", lambda p=pool: run_wavlm_free(key, p, pooled_feat(st, p), E2_MODES, "global", "E2"))
    FRAME_LAYERS[key] = layer_per_fold(f"{key}/valbest/meanstd")
    log(f"  {key}: layers for the learned pooling heads per fold: {FRAME_LAYERS[key]}")
    st, frames = wavlm_pass(key, "clean", FRAME_LAYERS[key])
    for pool in ("max", "meanstdmax"):
        guarded(f"E2 {key}/{pool}", lambda p=pool: run_wavlm_free(key, p, pooled_feat(st, p), E2_MODES, "global", "E2"))
    del st
    for pool in E2_LEARNED:
        guarded(f"E2 {key}/{pool}", lambda p=pool: run_wavlm_frames(key, p, frames, FRAME_LAYERS[key], "global", "E2"))
    del frames
    if key in ENCODERS:
        del ENCODERS[key]
    torch.cuda.empty_cache()
    INFO["timing"][f"E2 {key}"] = time.time() - t


def choose_finalists():
    mf = [c for c in SPEC if STAGE[c] in ("E0", "E1") and SPEC[c]["norm"] == "global"]
    wl = [c for c in SPEC if STAGE[c] == "E2"]
    if mf:
        FINAL["mfcc"] = max(mf, key=val_mean)
    if wl:
        FINAL["wavlm"] = max(wl, key=val_mean)
    log(f"finalists (validation UAR): {FINAL.get('mfcc')} {pc(val_mean(FINAL.get('mfcc', '')))}, "
        f"{FINAL.get('wavlm')} {pc(val_mean(FINAL.get('wavlm', '')))}")


def step_e3():
    choose_finalists()
    for k in ("mfcc", "wavlm"):
        if k in FINAL:
            guarded(f"E3 {FINAL[k]}", lambda c=FINAL[k]: eval_stored(c, EVAL_CONDS))
            if SPEC[FINAL[k]].get("key") in ENCODERS:
                del ENCODERS[SPEC[FINAL[k]]["key"]]
                torch.cuda.empty_cache()
