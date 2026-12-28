"""Output of a run: the results as CSV files and the settings and the environment as run.json.

Only data is written here. Tables, confidence intervals and comparisons are computed from these files afterwards
(ser.analysis), without a GPU and without the training code.
"""
import csv
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import torch

from . import data, settings
from .codehash import code_sha256
from .features import MODELS
from .metrics import spk_conf
from .results import CHOSEN, DESC, EPOCHS, FINAL, FRAME_LAYERS, HP, LAYERS, OOF, PARAMS, RAVP, RUNS, SPEC, STAGE, VAL, WSUM_W
from .runtime import DET_WARN, DEV, INFO, OUT, T0
from .settings import CLASSES, EVAL_CONDS, SEEDS

METRICS = ["acc", "uar", "macro_p", "macro_r", "macro_f1", "uar_F", "uar_M"]
STEPS = ["E0", "E1", "E2", "E3"]
_FREEZE = []          # pip freeze, read once


def table(name, header, rows):
    """Write one CSV file. It is written under a temporary name first, so a file is never left half-written."""
    path = os.path.join(OUT, name)
    with open(path + ".part", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    os.replace(path + ".part", path)


def have(cfg, cond):
    return cfg in RAVP if cond == "ravdess" else (cfg, cond) in OOF


def conf_spk(cfg, cond):
    """Confusion matrix of every speaker [speakers, true, predicted]. A recording is predicted by the model of the fold
    in which its speaker was a test speaker (RAVDESS: by all models), from the probabilities averaged over the seeds."""
    if cond == "ravdess":
        return spk_conf(data.RAV_Y, RAVP[cfg].argmax(1), data.RAV_SPK_I, int(data.RAV_SPK_I.max()) + 1)
    return spk_conf(data.Y, OOF[(cfg, cond)].argmax(1), data.SPK_I, len(data.SPEAKERS))


def step_of(run):
    """Step a run belongs to: the step that trained the configuration, or E3 for noise and RAVDESS."""
    return "E3" if run["cond"] != "clean" else STAGE[run["cfg"]]


def fold_seed(i):
    """Fold and seed of the i-th training run of a configuration (the runs go fold by fold, seed by seed)."""
    return i // len(SEEDS), SEEDS[i % len(SEEDS)]


def hp_columns(text):
    """'layer 6, lr 0.001' -> learning rate, SVM C, SVM gamma, layer."""
    d = dict(part.split(" ", 1) for part in text.split(", "))
    return [d.get("lr", ""), d.get("C", ""), d.get("gamma", ""), d.get("layer", "")]


def environment(final):
    if final and not _FREEZE:
        try:
            _FREEZE.extend(subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True,
                                          timeout=120).stdout.split())
        except Exception as e:
            _FREEZE.append(f"pip freeze failed: {e}")
    try:
        cpu = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
    except Exception:
        cpu = platform.processor()

    def ver(mod):
        try:
            return __import__(mod).__version__
        except Exception:
            return "n/a"

    return dict(
        host=platform.node(), slurm_job=os.environ.get("SLURM_JOB_ID", "none"), os=platform.platform(), device=str(DEV),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-", cpu=cpu, torch_threads=torch.get_num_threads(),
        python=platform.python_version(), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
        packages={m: ver(m) for m in ("torch", "transformers", "huggingface_hub", "librosa", "numpy", "scipy", "sklearn",
                                      "soundfile")},
        determinism=dict(use_deterministic_algorithms="True, warn_only=True", cudnn_deterministic=True, cudnn_benchmark=False,
                         flash_and_memory_efficient_attention=False,
                         CUBLAS_WORKSPACE_CONFIG=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                         PYTHONHASHSEED=os.environ.get("PYTHONHASHSEED")),
        ops_without_deterministic_kernel=sorted(DET_WARN), package_lock_id=os.environ.get("SER_LOCK_ID", "n/a"),
        code_sha256=code_sha256(), pip_freeze=list(_FREEZE))


def write_results(final=False):
    """Write everything known so far. Called after every step, so a run that is cut short still leaves its results."""
    os.makedirs(OUT, exist_ok=True)
    for step in STEPS:
        table(f"{step.lower()}_metrics.csv", ["config", "condition", "fold", "seed"] + METRICS,
              [[r["cfg"], r["cond"], r["fold"], r["seed"]] + [r[k] for k in METRICS] for r in RUNS if step_of(r) == step])

    rows = []
    for c in SPEC:
        s, p = SPEC[c], PARAMS.get(c, "")
        sv = isinstance(p, str) and p.endswith(" SV")
        rows.append([c, STAGE[c], s["kind"], s.get("key", "mfcc"), s.get("arch", ""), s.get("mode", ""), s["pool"], s["norm"],
                     p[:-3] if sv else p, "support vectors" if sv else "weights",
                     "/".join(k for k in ("mfcc", "wavlm") if FINAL.get(k) == c), DESC[c]])
    table("configs.csv", ["config", "step", "kind", "representation", "architecture", "layer_mode", "pooling", "normalisation",
                          "trainable_parameters", "parameter_unit", "finalist", "description"], rows)

    rows = []
    for c in SPEC:
        layer = {(f, s): l for f, s, l in CHOSEN.get(c, [])}
        ep = EPOCHS.get(c, [])
        for i, v in enumerate(VAL.get(c, [])):
            f, s = fold_seed(i)
            rows.append([c, f, s, v, ep[i] if i < len(ep) else "", layer.get((f, s), "")])
    table("validation.csv", ["config", "fold", "seed", "val_uar", "epochs", "layer"], rows)

    table("hyperparameters.csv", ["config", "fold", "learning_rate", "svm_c", "svm_gamma", "layer"],
          [[c, f] + hp_columns(text) for c in SPEC for f, text in enumerate(HP.get(c, []))])

    table("layers.csv", ["model", "pooling", "fold", "seed", "layer", "val_uar", "test_uar"],
          [[k, p, r["fold"], r["seed"], l, v, t] for (k, p), rs in LAYERS.items() for r in rs
           for l, (v, t) in enumerate(zip(r["val"], r["test"]))])

    table("layer_weights.csv", ["config", "fold", "seed", "layer", "weight"],
          [[c, *fold_seed(i), l, x] for c, v in WSUM_W.items() for i, w in enumerate(v) for l, x in enumerate(w)])

    rows = []
    for f, fd in enumerate(data.FOLDS):
        for part, key in (("train", "spk_tr"), ("validation", "spk_va"), ("test", "spk_te")):
            for s in fd[key]:
                mine = data.SPK == s
                rows.append([f, s, data.G[mine][0], part, int(mine.sum())])
    table("folds.csv", ["fold", "speaker", "gender", "part", "recordings"], rows)

    actors = sorted({it["actor"] for it in data.RAV})
    rows = []
    for c in SPEC:
        for cond in EVAL_CONDS:
            if have(c, cond):
                names = [f"ravdess_{a:02d}" for a in actors] if cond == "ravdess" else data.SPEAKERS
                for name, C in zip(names, conf_spk(c, cond).astype(int)):
                    rows.append([c, cond, name] + C.reshape(-1).tolist())
    table("confusion_by_speaker.csv", ["config", "condition", "speaker"] + [f"{t}_{p}" for t in CLASSES for p in CLASSES], rows)

    consts = {k: (v.pattern if hasattr(v, "pattern") else v) for k, v in vars(settings).items() if k.isupper()}
    info = dict(
        complete=bool(final), written=time.strftime("%Y-%m-%d %H:%M:%S"), seconds_since_start=round(time.time() - T0),
        environment=environment(final), settings=consts,
        encoders={k: INFO["encoders"].get(k, MODELS[k]) for k in MODELS}, data=INFO.get("data"),
        fold_check=INFO.get("fold_check"), finalists=dict(FINAL), frame_layers=dict(FRAME_LAYERS),
        seconds_per_step=INFO["timing"], errors=INFO["errors"],
        files={"e0_metrics.csv ... e3_metrics.csv": "metrics of every configuration, condition, fold and seed, by step",
               "configs.csv": "what every configuration is", "validation.csv": "validation UAR, epochs and chosen layer",
               "hyperparameters.csv": "values chosen on validation in every fold", "layers.csv": "UAR of every WavLM layer",
               "layer_weights.csv": "learned weights of the sum of layers", "folds.csv": "speakers of every fold",
               "confusion_by_speaker.csv": "confusion matrix of every speaker, columns <true>_<predicted>"})
    path = os.path.join(OUT, "run.json")
    with open(path + ".part", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o))
        f.write("\n")
    os.replace(path + ".part", path)
