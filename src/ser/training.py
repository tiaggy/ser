"""Training: linear heads (one per layer, and on a weighted sum of layers) and the loop for the neural models."""
import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .metrics import uar
from .runtime import DEV
from .settings import LIN, SEEDS, SEQ

# ----------------------------------------------------------------------------- linear heads


def train_linear(Xtr, ytr, Xva, yva, seed):
    """Independent linear heads, one per layer, trained in parallel. X: [N, L, D]."""
    torch.manual_seed(seed)
    mu = Xtr.mean(0, keepdims=True)
    sd = Xtr.std(0, keepdims=True) + 1e-5
    Xt = torch.from_numpy((Xtr - mu) / sd).float().to(DEV)
    Xv = torch.from_numpy((Xva - mu) / sd).float().to(DEV)
    yt = torch.from_numpy(ytr).long().to(DEV)
    N, L, D = Xt.shape
    g = torch.Generator().manual_seed(seed)
    bound = 1.0 / np.sqrt(D)
    W = nn.Parameter(((torch.rand(L, D, 6, generator=g) * 2 - 1) * bound).to(DEV))
    b = nn.Parameter(((torch.rand(L, 6, generator=g) * 2 - 1) * bound).to(DEV))
    opt = torch.optim.AdamW([W, b], lr=LIN["lr"], weight_decay=LIN["weight_decay"])
    best = np.full(L, -1.0)
    bestW, bestb = W.detach().clone(), b.detach().clone()
    bad = np.zeros(L, dtype=int)
    epochs = 0
    for ep in range(LIN["max_epochs"]):
        epochs = ep + 1
        perm = torch.randperm(N, generator=g).to(DEV)
        for i in range(0, N, LIN["batch"]):
            idx = perm[i:i + LIN["batch"]]
            logits = torch.einsum("nld,ldc->nlc", Xt[idx], W) + b
            n = logits.shape[0]
            ce = F.cross_entropy(logits.reshape(-1, 6), yt[idx].repeat_interleave(L), reduction="none")
            loss = ce.view(n, L).mean(0).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            pv = (torch.einsum("nld,ldc->nlc", Xv, W) + b).argmax(-1).cpu().numpy()
            for l in range(L):
                u = uar(yva, pv[:, l])
                if u > best[l] + 1e-9:
                    best[l], bad[l] = u, 0
                    bestW[l], bestb[l] = W[l], b[l]
                else:
                    bad[l] += 1
        if (bad >= LIN["patience"]).all():
            break
    return dict(mu=mu, sd=sd, W=bestW, b=bestb, best_val=best, epochs=epochs)


def predict_linear(h, X):
    Xt = torch.from_numpy((X - h["mu"]) / h["sd"]).float().to(DEV)
    with torch.no_grad():
        return torch.softmax(torch.einsum("nld,ldc->nlc", Xt, h["W"]) + h["b"], -1).cpu().numpy()


def train_wsum(Xtr, ytr, Xva, yva, seed):
    """Linear head on a learned softmax-weighted sum of the per-layer pooled features (SUPERB-style). X: [N, L, D]."""
    torch.manual_seed(seed)
    mu = Xtr.mean(0, keepdims=True)
    sd = Xtr.std(0, keepdims=True) + 1e-5
    Xt = torch.from_numpy((Xtr - mu) / sd).float().to(DEV)
    Xv = torch.from_numpy((Xva - mu) / sd).float().to(DEV)
    yt = torch.from_numpy(ytr).long().to(DEV)
    N, L, D = Xt.shape
    g = torch.Generator().manual_seed(seed)
    bound = 1.0 / np.sqrt(D)
    a = nn.Parameter(torch.zeros(L, device=DEV))
    W = nn.Parameter(((torch.rand(D, 6, generator=g) * 2 - 1) * bound).to(DEV))
    b = nn.Parameter(((torch.rand(6, generator=g) * 2 - 1) * bound).to(DEV))
    opt = torch.optim.AdamW([a, W, b], lr=LIN["lr"], weight_decay=LIN["weight_decay"])

    def logits(X):
        return torch.einsum("nld,l->nd", X, torch.softmax(a, 0)) @ W + b

    best, bad, epochs = -1.0, 0, 0
    keep = (a.detach().clone(), W.detach().clone(), b.detach().clone())
    for ep in range(LIN["max_epochs"]):
        epochs = ep + 1
        perm = torch.randperm(N, generator=g).to(DEV)
        for i in range(0, N, LIN["batch"]):
            idx = perm[i:i + LIN["batch"]]
            loss = F.cross_entropy(logits(Xt[idx]), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            u = uar(yva, logits(Xv).argmax(1).cpu().numpy())
        if u > best + 1e-9:
            best, bad, keep = u, 0, (a.detach().clone(), W.detach().clone(), b.detach().clone())
        else:
            bad += 1
        if bad >= LIN["patience"]:
            break
    return dict(mu=mu, sd=sd, a=keep[0], W=keep[1], b=keep[2], best_val=best, epochs=epochs)


def predict_wsum(h, X):
    Xt = torch.from_numpy((X - h["mu"]) / h["sd"]).float().to(DEV)
    with torch.no_grad():
        return torch.softmax(torch.einsum("nld,l->nd", Xt, torch.softmax(h["a"], 0)) @ h["W"] + h["b"], -1).cpu().numpy()


# ----------------------------------------------------------------------------- neural models


def predict_net(model, n, get_batch, bs=256):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, n, bs):
            xb, lb = get_batch(torch.arange(i, min(i + bs, n), device=DEV))
            out.append(torch.softmax(model(xb, lb), -1).cpu().numpy())
    return np.concatenate(out)


def fit_net(make, get_batch, n_tr, ytr, predict_val, yva, seed, lr, warm_epochs=0):
    """AdamW, early stop on validation UAR, checkpoint = best validation epoch, gradient clipping."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = make().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=SEQ["weight_decay"])
    warm = warm_epochs * math.ceil(n_tr / SEQ["batch"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm)) if warm else None
    g = torch.Generator().manual_seed(seed)
    best, bad, state, epochs = -1.0, 0, copy.deepcopy(model.state_dict()), 0
    for ep in range(SEQ["max_epochs"]):
        epochs = ep + 1
        model.train()
        perm = torch.randperm(n_tr, generator=g).to(DEV)
        for i in range(0, n_tr, SEQ["batch"]):
            b = perm[i:i + SEQ["batch"]]
            if len(b) < 2:
                continue
            xb, lb = get_batch(b)
            loss = F.cross_entropy(model(xb, lb), ytr[b])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), SEQ["clip"])
            opt.step()
            if sched is not None:
                sched.step()
        u = uar(yva, predict_val(model).argmax(1))
        if u > best + 1e-9:
            best, bad, state = u, 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if bad >= SEQ["patience"]:
            break
    model.load_state_dict(state)
    return model, best, epochs


def fit_lr_seeds(train):
    """Learning rate chosen on validation with seed 0; then all seeds with that rate. Yields (seed, model, val, epochs)."""
    best = None
    for lr in SEQ["lr_grid"]:
        r = train(SEEDS[0], lr)
        if best is None or r[1] > best[1][1] + 1e-9:
            best = (lr, r)
    lr = best[0]
    out = []
    for seed in SEEDS:
        out.append((seed,) + (best[1] if seed == SEEDS[0] else train(seed, lr)))
    return lr, out


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
