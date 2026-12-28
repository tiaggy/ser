"""Data: reading the audio, additive noise, the two corpora in memory and the speaker-independent folds.

build_data() and make_folds() fill the variables below; the other modules read them as data.ITEMS, data.Y, ...
"""
import os

import numpy as np

from .downloads import sha256_files
from .runtime import DATA, INFO
from .settings import CLASSES, CREMA_RE, N_FOLDS, NOISE_SEED, RAV_MAP, SPLIT_SEED, SR, VAL_FRAC

ITEMS, RAV = [], []                      # CREMA-D and RAVDESS clips: dict(name, emo, gender, audio, ...)
Y = G = SPK = SPK_I = None               # CREMA-D, one value per clip: class index, gender, speaker, speaker index
SPEAKERS = []                            # CREMA-D speakers, sorted
RAV_Y = RAV_G = RAV_SPK_I = None         # RAVDESS, one value per clip: class index, gender, actor index
FOLDS, SPK_FOLD = [], {}                 # folds: dict(spk_tr, spk_va, spk_te, tr, va, te); speaker -> test fold


def load_audio(path):
    import soundfile as sf
    from scipy.signal import resample_poly
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        g = int(np.gcd(sr, SR))
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def check_audio(x):
    if len(x) < int(0.3 * SR):
        raise ValueError(f"too short ({len(x)} samples)")
    if not np.isfinite(x).all() or float(np.abs(x).max()) == 0.0:
        raise ValueError("silent or non-finite")


def add_noise(x, snr, idx):
    rng = np.random.default_rng([NOISE_SEED, int(snr), int(idx)])
    n = rng.standard_normal(len(x))
    p_sig = float(np.mean(x.astype(np.float64) ** 2))
    n *= np.sqrt(p_sig / (10.0 ** (snr / 10.0)) / float(np.mean(n ** 2)))
    return (x + n).astype(np.float32)


def audio_iter(cond):
    if cond == "ravdess":
        for it in RAV:
            yield it["audio"]
    elif cond == "clean":
        for it in ITEMS:
            yield it["audio"]
    else:
        snr = int(cond[3:])
        for i, it in enumerate(ITEMS):
            yield add_noise(it["audio"], snr, i)


def n_of(cond):
    return len(RAV) if cond == "ravdess" else len(ITEMS)


def audio_lens(cond):
    return np.array([len(it["audio"]) for it in (RAV if cond == "ravdess" else ITEMS)])


def build_data(cfiles, demo, rfiles):
    global ITEMS, RAV, Y, G, SPK, SPK_I, SPEAKERS, RAV_Y, RAV_G, RAV_SPK_I
    ITEMS, bad = [], []
    for name in sorted(cfiles):
        spk, sent, emo, lvl = CREMA_RE.match(name).groups()
        if emo not in CLASSES:
            continue
        try:
            x = load_audio(cfiles[name])
            check_audio(x)
        except Exception as e:
            bad.append((name, str(e)))
            continue
        ITEMS.append(dict(name=name, spk=spk, sent=sent, emo=emo, lvl=lvl, gender=demo.get(spk, "U"), audio=x))
    RAV, rbad = [], []
    for p in rfiles:
        parts = os.path.basename(p)[:-4].split("-")
        if len(parts) != 7 or parts[2] not in RAV_MAP:
            continue
        try:
            x = load_audio(p)
            check_audio(x)
        except Exception as e:
            rbad.append((os.path.basename(p), str(e)))
            continue
        actor = int(parts[6])
        RAV.append(dict(name=os.path.basename(p), emo=RAV_MAP[parts[2]], actor=actor,
                        gender="M" if actor % 2 == 1 else "F", audio=x))
    Y = np.array([CLASSES.index(it["emo"]) for it in ITEMS])
    G = np.array([it["gender"] for it in ITEMS])
    SPK = np.array([it["spk"] for it in ITEMS])
    SPEAKERS = sorted(set(SPK))
    SPK_I = np.array([SPEAKERS.index(s) for s in SPK])
    RAV_Y = np.array([CLASSES.index(it["emo"]) for it in RAV])
    RAV_G = np.array([it["gender"] for it in RAV])
    actors = sorted(set(it["actor"] for it in RAV))
    RAV_SPK_I = np.array([actors.index(it["actor"]) for it in RAV])
    INFO["data"] = dict(
        crema_wav_found=len(cfiles), crema_used=len(ITEMS), crema_excluded=bad, speakers=len(SPEAKERS),
        speakers_by_gender={g_: int(sum(1 for s in SPEAKERS if G[SPK == s][0] == g_)) for g_ in ("F", "M", "U")},
        crema_class_counts={c: int((Y == i).sum()) for i, c in enumerate(CLASSES)},
        crema_dur_s=[float(np.mean([len(it["audio"]) for it in ITEMS]) / SR),
                     float(min(len(it["audio"]) for it in ITEMS) / SR), float(max(len(it["audio"]) for it in ITEMS) / SR)],
        crema_sha256=sha256_files(list(cfiles.values())), ravdess_sha256=sha256_files(rfiles),
        demographics_sha256=sha256_files([os.path.join(DATA, "VideoDemographics.csv")])
        if os.path.exists(os.path.join(DATA, "VideoDemographics.csv")) else "missing",
        demographics_loaded=bool(demo), ravdess_files=len(rfiles), ravdess_used=len(RAV), ravdess_excluded=rbad,
        ravdess_actors=len(actors), ravdess_class_counts={c: int((RAV_Y == i).sum()) for i, c in enumerate(CLASSES)})


def make_folds():
    global FOLDS, SPK_FOLD
    spk_g = {s: G[SPK == s][0] for s in SPEAKERS}
    rng = np.random.default_rng(SPLIT_SEED)
    SPK_FOLD, k = {}, 0
    for g_ in sorted(set(spk_g.values())):
        s = sorted(x for x in spk_g if spk_g[x] == g_)
        rng.shuffle(s)
        for sp in s:
            SPK_FOLD[sp] = k % N_FOLDS
            k += 1
    FOLDS = []
    for f in range(N_FOLDS):
        test = sorted(s for s in SPEAKERS if SPK_FOLD[s] == f)
        rest = sorted(s for s in SPEAKERS if SPK_FOLD[s] != f)
        n_val = int(round(VAL_FRAC * len(rest)))
        r = np.random.default_rng(SPLIT_SEED + 100 + f)
        val = []
        for g_ in sorted(set(spk_g[s] for s in rest)):
            s = sorted(x for x in rest if spk_g[x] == g_)
            r.shuffle(s)
            val += s[:int(round(n_val * len(s) / len(rest)))]
        train = sorted(set(rest) - set(val))
        FOLDS.append(dict(spk_tr=train, spk_va=sorted(val), spk_te=test,
                          tr=np.where(np.isin(SPK, train))[0], va=np.where(np.isin(SPK, val))[0],
                          te=np.where(np.isin(SPK, test))[0]))


def check_folds():
    rows, ok = [], True
    tested = np.zeros(len(ITEMS), int)
    for f, d in enumerate(FOLDS):
        tr, va, te = set(d["spk_tr"]), set(d["spk_va"]), set(d["spk_te"])
        ov = (len(tr & va), len(tr & te), len(va & te))
        clip_ov = (len(np.intersect1d(d["tr"], d["va"])), len(np.intersect1d(d["tr"], d["te"])),
                   len(np.intersect1d(d["va"], d["te"])))
        cover = len(d["tr"]) + len(d["va"]) + len(d["te"]) == len(ITEMS)
        tested[d["te"]] += 1
        good = ov == (0, 0, 0) and clip_ov == (0, 0, 0) and cover
        ok &= good

        def gc(ss):
            return f"{len(ss)} ({sum(G[SPK == s][0] == 'F' for s in ss)}F/{sum(G[SPK == s][0] == 'M' for s in ss)}M)"

        rows.append(dict(fold=f + 1, train=gc(d["spk_tr"]), val=gc(d["spk_va"]), test=gc(d["spk_te"]),
                         clips=(len(d["tr"]), len(d["va"]), len(d["te"])), spk_overlap=ov, clip_overlap=clip_ov,
                         all_clips_assigned=cover, ok=good))
    once = bool((tested == 1).all())
    INFO["fold_check"] = dict(rows=rows, each_clip_tested_once=once, ok=bool(ok and once),
                              n_speakers_is_91=len(SPEAKERS) == 91, n_clips_is_7442=len(ITEMS) == 7442)
    if not (ok and once):
        raise RuntimeError("FOLD CHECK FAILED - stopping before any training")


def data_tag(cond):
    if cond == "ravdess":
        return INFO["data"]["ravdess_sha256"][:12]
    tag = INFO["data"]["crema_sha256"][:12]
    return tag if cond == "clean" else f"{tag}_ns{NOISE_SEED}"


def ycg(cond, fd):
    if cond == "ravdess":
        return RAV_Y, RAV_G, None
    return Y[fd["te"]], G[fd["te"]], fd["te"]


def idx_of(cond, fd):
    return np.arange(len(RAV)) if cond == "ravdess" else fd["te"]
