"""Models: pooling over time, the MFCC sequence models and the head on WavLM frames."""
import math

import torch
import torch.nn as nn

from .settings import FRAME_ATT_HIDDEN, MFCC_KW, SEQ


def tmask(T, lens):
    return torch.arange(T, device=lens.device)[None, :] < lens[:, None]


class Pool(nn.Module):
    """Frames x [B,T,H] + lengths -> one vector per clip."""

    def __init__(self, kind, h, att_hidden=None):
        super().__init__()
        self.kind = kind
        if kind in ("attn", "attnstats"):
            a = att_hidden or h
            self.w = nn.Linear(h, a)
            self.v = nn.Linear(a, 1, bias=False)
        self.out_dim = 2 * h if kind in ("meanstd", "attnstats") else h

    def forward(self, x, lens):
        m = tmask(x.shape[1], lens)
        if self.kind == "last":
            H = x.shape[2] // 2
            fw = x[torch.arange(x.shape[0], device=x.device), (lens - 1).clamp(min=0), :H]
            return torch.cat([fw, x[:, 0, H:]], 1)
        if self.kind == "max":
            return x.masked_fill(~m[..., None], float("-inf")).max(1).values
        if self.kind in ("mean", "meanstd"):
            mf = m.float()[..., None]
            mu = (x * mf).sum(1) / mf.sum(1).clamp(min=1)
            if self.kind == "mean":
                return mu
            var = (((x - mu[:, None]) ** 2) * mf).sum(1) / mf.sum(1).clamp(min=1)
            return torch.cat([mu, torch.sqrt(var + 1e-5)], 1)
        e = self.v(torch.tanh(self.w(x))).squeeze(-1)
        a = torch.softmax(e.masked_fill(~m, float("-inf")), 1)[..., None]
        mu = (a * x).sum(1)
        if self.kind == "attn":
            return mu
        var = (a * (x - mu[:, None]) ** 2).sum(1)
        return torch.cat([mu, torch.sqrt(var + 1e-5)], 1)


class SeqNet(nn.Module):
    """MFCC frames [B,C,T] -> encoder -> frame features [B,T',H] -> pooling -> dropout -> linear (6 classes)."""

    def __init__(self, arch, pool):
        super().__init__()
        c_in = MFCC_KW["n_mfcc"]
        self.arch = arch
        if arch == "cnn1d":
            def blk(i, o, k):
                return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.ReLU())

            self.b1, self.b2, self.b3 = blk(c_in, 64, 5), blk(64, 128, 5), blk(128, 128, 3)
            self.mp = nn.MaxPool1d(2)
            h = 128
        elif arch in ("bilstm", "cnn_bilstm"):
            self.front = None
            if arch == "cnn_bilstm":
                def blk(i, o, k):
                    return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(2))

                self.front = nn.Sequential(blk(c_in, 64, 5), blk(64, 128, 5))
                c_in = 128
            self.lstm = nn.LSTM(c_in, 128, batch_first=True, bidirectional=True)
            h = 256
        elif arch == "transformer":
            self.d = d = 128
            self.sub = nn.Sequential(nn.Conv1d(c_in, d, 3, stride=2, padding=1), nn.GELU())
            layer = nn.TransformerEncoderLayer(d, 4, 256, 0.1, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d)
            h = d
        else:
            raise ValueError(arch)
        if pool == "last" and arch not in ("bilstm", "cnn_bilstm"):
            raise ValueError("last-state pooling needs a recurrent encoder")
        self.pool = Pool(pool, h)
        self.drop = nn.Dropout(SEQ["dropout"])
        self.fc = nn.Linear(self.pool.out_dim, 6)

    def encode(self, x, lens):
        if self.arch == "cnn1d":
            x = self.mp(self.b1(x))
            lens = lens // 2
            x = self.mp(self.b2(x))
            lens = (lens // 2).clamp(min=1)
            return self.b3(x).transpose(1, 2), lens
        if self.arch == "transformer":
            x = self.sub(x).transpose(1, 2)
            lens = ((lens - 1) // 2 + 1).clamp(min=1, max=x.shape[1])
            T = x.shape[1]
            pos = torch.arange(T, device=x.device, dtype=torch.float32)[:, None]
            div = torch.exp(torch.arange(0, self.d, 2, device=x.device, dtype=torch.float32) * (-math.log(10000.0) / self.d))
            pe = torch.zeros(T, self.d, device=x.device)
            pe[:, 0::2] = torch.sin(pos * div)
            pe[:, 1::2] = torch.cos(pos * div)
            pad = torch.arange(T, device=x.device)[None, :] >= lens[:, None]
            return self.norm(self.enc(x + pe, src_key_padding_mask=pad)), lens
        if self.front is not None:
            x = self.front(x)
            lens = lens // 4
        lens = lens.clamp(min=1, max=x.shape[-1])
        x = x.transpose(1, 2)
        packed = nn.utils.rnn.pack_padded_sequence(x, lens.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])
        return out, lens

    def forward(self, x, lens):
        h, lens = self.encode(x, lens)
        return self.fc(self.drop(self.pool(h, lens)))


class FrameHead(nn.Module):
    """Frozen WavLM frames of one layer [B,T,D] (standardised) -> learned pooling -> dropout -> linear."""

    def __init__(self, d, pool):
        super().__init__()
        self.pool = Pool(pool, d, FRAME_ATT_HIDDEN)
        self.drop = nn.Dropout(SEQ["dropout"])
        self.fc = nn.Linear(self.pool.out_dim, 6)

    def forward(self, x, lens):
        return self.fc(self.drop(self.pool(x, lens)))


def nparams(m):
    return int(sum(p.numel() for p in m.parameters()))
