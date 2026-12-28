"""Features: MFCC and the hidden states of the frozen WavLM encoders, both cached on disk."""
import hashlib
import json
import os
import time

import numpy as np
import torch

from .data import audio_iter, audio_lens, data_tag, n_of
from .runtime import CACHE, DEV, INFO, log
from .settings import MFCC_KW, SR, WAVLM_CONV, WAVLM_REV

MF = {}              # MFCC features: norm -> cond -> dict(seq, lens, mean, std)
MODELS = {}          # WavLM key -> dict(repo, revision, path); filled by run.main()
ENCODERS = {}        # WavLM key -> (feature extractor, model), while the encoder is in memory


def params_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:10]


# ----------------------------------------------------------------------------- MFCC


def mfcc_feats(cond):
    f = os.path.join(CACHE, f"mfcc_{params_hash(MFCC_KW)}_{cond}_{data_tag(cond)}_n{n_of(cond)}.npz")
    if os.path.exists(f):
        z = np.load(f)
        return dict(seq=z["seq"], lens=z["lens"], mean=z["mean"], std=z["std"])
    import librosa
    seqs = [librosa.feature.mfcc(y=x, sr=SR, **MFCC_KW).astype(np.float32) for x in audio_iter(cond)]
    lens = np.array([s.shape[1] for s in seqs], dtype=np.int64)
    X = np.zeros((len(seqs), MFCC_KW["n_mfcc"], int(lens.max())), np.float32)
    for i, s in enumerate(seqs):
        X[i, :, :s.shape[1]] = s
    d = dict(seq=X, lens=lens, mean=np.stack([s.mean(1) for s in seqs]), std=np.stack([s.std(1) for s in seqs]))
    np.savez(f, **d)
    return d


def mfcc(norm, cond):
    if cond not in MF.setdefault(norm, {}):
        MF[norm][cond] = mfcc_feats(cond)
    return MF[norm][cond]


def meanstd(d):
    return np.concatenate([d["mean"], d["std"]], 1)


def seq_stats(d, tr):
    X, Ls = d["seq"][tr], d["lens"][tr]
    mask = (np.arange(X.shape[2])[None, :] < Ls[:, None])[:, None, :]
    cnt = mask.sum()
    mu = (X * mask).sum((0, 2)) / cnt
    sd = np.sqrt((((X - mu[None, :, None]) ** 2) * mask).sum((0, 2)) / cnt) + 1e-5
    return mu, sd


def cnn_tensors(d, idx, mu, sd):
    X, Ls = d["seq"][idx], d["lens"][idx]
    mask = np.arange(X.shape[2])[None, :] < Ls[:, None]
    X = (X - mu[None, :, None]) / sd[None, :, None] * mask[:, None, :]
    return torch.from_numpy(X.astype(np.float32)).to(DEV), torch.from_numpy(Ls).long().to(DEV)


# ----------------------------------------------------------------------------- WavLM


def wavlm_lens(n_samples):
    n = np.asarray(n_samples, dtype=np.int64)
    for k, s in WAVLM_CONV:
        n = (n - k) // s + 1
    return n


def load_encoder(key):
    from transformers import AutoFeatureExtractor, Wav2Vec2FeatureExtractor, WavLMModel
    if key not in ENCODERS:
        path = MODELS[key]["path"]
        try:
            fe = AutoFeatureExtractor.from_pretrained(path)
        except Exception:
            fe = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=SR, do_normalize=True)
        model = WavLMModel.from_pretrained(path).to(DEV).eval()
        ENCODERS[key] = (fe, model)
        INFO["encoders"][key] = dict(MODELS[key], params=int(sum(p.numel() for p in model.parameters())),
                                     do_normalize=bool(getattr(fe, "do_normalize", None)),
                                     n_hidden_states=int(model.config.num_hidden_layers) + 1)
    return ENCODERS[key]


def wavlm_feats(key, cond):
    f = os.path.join(CACHE, f"{key}_{WAVLM_REV[key][:8]}_{cond}_{data_tag(cond)}_n{n_of(cond)}.npz")
    if os.path.exists(f):
        z = np.load(f)
        return z["mean"].astype(np.float32), z["std"].astype(np.float32)
    fe, model = load_encoder(key)
    means, stds = [], []
    for i, x in enumerate(audio_iter(cond)):
        iv = fe(x, sampling_rate=SR, return_tensors="pt").input_values.to(DEV)
        with torch.inference_mode():
            hs = model(iv, output_hidden_states=True).hidden_states
        h = torch.stack(hs, 0)[:, 0].float()
        means.append(h.mean(1).cpu().numpy())
        stds.append(h.std(1, unbiased=False).cpu().numpy())
        if (i + 1) % 2000 == 0:
            log(f"  {key} {cond}: {i + 1}/{n_of(cond)}")
    M, S = np.stack(means).astype(np.float32), np.stack(stds).astype(np.float32)
    np.savez(f, mean=M.astype(np.float16), std=S.astype(np.float16))
    return M, S


class Frames:
    """Ragged WavLM frames of one layer for one condition, fp16 on the GPU: X [sum of T, D] + lengths."""

    def __init__(self, X, lens):
        self.X = X
        self.lens = torch.from_numpy(np.asarray(lens)).long().to(X.device)
        self.off = torch.cumsum(self.lens, 0) - self.lens

    def batch(self, idx, mu, sd):
        L = self.lens[idx]
        T = int(L.max())
        t = torch.arange(T, device=self.X.device)
        pos = self.off[idx][:, None] + torch.minimum(t[None, :], (L - 1)[:, None])
        m = t[None, :] < L[:, None]
        return (self.X[pos].float() - mu) / sd * m[..., None], L

    def rows_of(self, idx):
        sel = torch.zeros(len(self.lens), dtype=torch.bool, device=self.X.device)
        sel[torch.as_tensor(idx, device=self.X.device)] = True
        return torch.repeat_interleave(sel, self.lens)

    def stats(self, idx):
        rows = torch.nonzero(self.rows_of(idx)).squeeze(1)
        s = torch.zeros(self.X.shape[1], dtype=torch.float64, device=self.X.device)
        s2 = torch.zeros_like(s)
        for i in range(0, len(rows), 1 << 18):
            c = self.X[rows[i:i + (1 << 18)]].double()
            s += c.sum(0)
            s2 += (c * c).sum(0)
        mu = s / len(rows)
        sd = torch.sqrt((s2 / len(rows) - mu ** 2).clamp(min=0)) + 1e-5
        return mu.float(), sd.float()


def wavlm_pass(key, cond, frame_layers=()):
    """Per-layer mean/std (the cache of ser_bp.sh) and max over time; optionally the frames of some layers (GPU, fp16,
    never written to disk). Returns ({M,S,X}: [N, L, D] each, {layer: Frames})."""
    base = os.path.join(CACHE, f"{key}_{WAVLM_REV[key][:8]}_{cond}_{data_tag(cond)}_n{n_of(cond)}")
    f_ms, f_mx = base + ".npz", base + "_max.npz"
    frame_layers = sorted(set(int(l) for l in frame_layers))
    if os.path.exists(f_ms) and os.path.exists(f_mx) and not frame_layers:
        z, zx = np.load(f_ms), np.load(f_mx)
        return dict(M=z["mean"].astype(np.float32), S=z["std"].astype(np.float32), X=zx["max"].astype(np.float32)), {}
    fe, model = load_encoder(key)
    lens = wavlm_lens(audio_lens(cond))
    D = int(model.config.hidden_size)
    frames = {l: torch.empty(int(lens.sum()), D, dtype=torch.float16, device=DEV) for l in frame_layers}
    means, stds, maxs, off = [], [], [], 0
    t = time.time()
    for i, x in enumerate(audio_iter(cond)):
        iv = fe(x, sampling_rate=SR, return_tensors="pt").input_values.to(DEV)
        with torch.inference_mode():
            hs = model(iv, output_hidden_states=True).hidden_states
        h = torch.stack(hs, 0)[:, 0].float()
        T = h.shape[1]
        if T != lens[i]:
            raise RuntimeError(f"{key} {cond} clip {i}: {T} frames, expected {lens[i]}")
        means.append(h.mean(1).cpu().numpy())
        stds.append(h.std(1, unbiased=False).cpu().numpy())
        maxs.append(h.max(1).values.cpu().numpy())
        for l in frame_layers:
            frames[l][off:off + T] = h[l].half()
        off += T
    log(f"  {key} {cond}: WavLM pass over {n_of(cond)} clips in {time.time() - t:.0f}s (frames of layers {frame_layers})")
    if os.path.exists(f_ms):  # mean/std exactly as ser_bp.sh cached them
        z = np.load(f_ms)
        M, S = z["mean"].astype(np.float32), z["std"].astype(np.float32)
    else:
        M, S = np.stack(means).astype(np.float16), np.stack(stds).astype(np.float16)
        np.savez(f_ms, mean=M, std=S)
        M, S = M.astype(np.float32), S.astype(np.float32)
    X = np.stack(maxs).astype(np.float16)
    np.savez(f_mx, max=X)
    return dict(M=M, S=S, X=X.astype(np.float32)), {l: Frames(frames[l], lens) for l in frame_layers}


def wavlm_stats(key, cond, need_max):
    if need_max:
        return wavlm_pass(key, cond)[0]
    M, S = wavlm_feats(key, cond)
    return dict(M=M, S=S)


POOL_PARTS = {"mean": ["M"], "std": ["S"], "max": ["X"], "meanstd": ["M", "S"], "meanstdmax": ["M", "S", "X"]}


def pooled_feat(st, pool):
    parts = POOL_PARTS[pool]
    return st[parts[0]] if len(parts) == 1 else np.concatenate([st[p] for p in parts], axis=2)
