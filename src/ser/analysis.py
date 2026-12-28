"""Reading a results folder, and the statistics computed from it.

    from ser.analysis import Results
    R = Results("ser_thesis_<jobid>")
    R.ms("mfcc/cnn_bilstm/mean", "clean")          # mean and standard deviation of UAR over the folds, %
    R.pair("wavlm_large/valbest/meanstd", "mfcc/cnn_bilstm/mean")   # paired difference with its 95% interval

    python -m ser.analysis ser_thesis_<jobid>      # a short summary of the run

Needs only numpy: no GPU, no torch, no training code. The confidence intervals are a bootstrap over speakers
(settings.BOOT_B resamples, seed settings.BOOT_SEED, the same resamples for both sides of a pair), computed from
confusion_by_speaker.csv.
"""
import csv
import json
import os
import sys

import numpy as np

from .metrics import boot_uar, metrics_from_conf
from .settings import N_FOLDS

STEP_FILES = ["e0_metrics.csv", "e1_metrics.csv", "e2_metrics.csv", "e3_metrics.csv"]


def read(folder, name):
    with open(os.path.join(folder, name), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(text):
    return float(text) if text != "" else None


class Results:
    def __init__(self, folder):
        self.folder = folder
        with open(os.path.join(folder, "run.json"), encoding="utf-8") as f:
            self.info = json.load(f)
        self.classes = self.info["settings"]["CLASSES"]
        self.fin = self.info["finalists"]
        self.config = {r["config"]: r for r in read(folder, "configs.csv")}
        self.stage = {c: r["step"] for c, r in self.config.items()}

        self.runs = {}                       # (config, condition) -> rows with fold, seed and the metrics as numbers
        for name in STEP_FILES:
            for r in read(folder, name):
                row = {k: (int(v) if k in ("fold", "seed") else float(v)) for k, v in r.items() if k not in ("config", "condition")}
                self.runs.setdefault((r["config"], r["condition"]), []).append(row)
        self.configs = sorted({c for c, _ in self.runs})

        self.val = {}                        # config -> validation UAR, epochs and chosen layer, in training order
        for r in read(folder, "validation.csv"):
            d = self.val.setdefault(r["config"], dict(val_uar=[], epochs=[], chosen=[]))
            d["val_uar"].append(float(r["val_uar"]))
            if r["epochs"] != "":
                d["epochs"].append(int(r["epochs"]))
            if r["layer"] != "":
                d["chosen"].append((int(r["fold"]), int(r["seed"]), int(r["layer"])))
        self.hp = {}                         # config -> chosen values per fold
        for r in read(folder, "hyperparameters.csv"):
            self.hp.setdefault(r["config"], []).append(
                dict(lr=num(r["learning_rate"]), C=num(r["svm_c"]), gamma=num(r["svm_gamma"]),
                     layer=int(r["layer"]) if r["layer"] != "" else None))

        self.layers = {}                     # (model, pooling) -> {(fold, seed): (validation UAR per layer, test UAR per layer)}
        for r in read(folder, "layers.csv"):
            d = self.layers.setdefault((r["model"], r["pooling"]), {}).setdefault((int(r["fold"]), int(r["seed"])), ([], []))
            d[0].append(float(r["val_uar"]))
            d[1].append(float(r["test_uar"]))
        self.weights = {}                    # config -> [runs, layers]
        for r in read(folder, "layer_weights.csv"):
            self.weights.setdefault(r["config"], {}).setdefault((int(r["fold"]), int(r["seed"])), []).append(float(r["weight"]))
        self.weights = {c: np.array(list(v.values())) for c, v in self.weights.items()}

        self.folds = read(folder, "folds.csv")
        self.speakers, by = {}, {}           # (config, condition) -> speakers in file order; -> [speakers, true, predicted]
        for r in read(folder, "confusion_by_speaker.csv"):
            k = (r["config"], r["condition"])
            self.speakers.setdefault(k, []).append(r["speaker"])
            by.setdefault(k, []).append([[int(r[f"{t}_{p}"]) for p in self.classes] for t in self.classes])
        self.spk_conf = {k: np.array(v, dtype=float) for k, v in by.items()}
        self.conf = {k: v.sum(0) for k, v in self.spk_conf.items()}        # pooled over the speakers

    # ------------------------------------------------------------------------- fold statistics
    def fold_values(self, cfg, cond="clean", key="uar"):
        """Value of every fold, %: the mean over the seeds."""
        rows = self.runs[(cfg, cond)]
        return np.array([np.mean([r[key] for r in rows if r["fold"] == f]) for f in range(N_FOLDS)]) * 100

    def ms(self, cfg, cond="clean", key="uar"):
        v = self.fold_values(cfg, cond, key)
        return float(v.mean()), float(v.std())

    def seed_sd(self, cfg, cond="clean", key="uar"):
        rows = self.runs[(cfg, cond)]
        return float(np.mean([np.std([r[key] for r in rows if r["fold"] == f]) for f in range(N_FOLDS)]) * 100)

    def valm(self, cfg):
        return float(np.mean(self.val[cfg]["val_uar"]) * 100)

    def epochs(self, cfg):
        return float(np.mean(self.val[cfg]["epochs"]))

    def params(self, cfg):
        return float(self.config[cfg]["trainable_parameters"])

    def layer_curve(self, model, pool, which):
        """UAR of every layer, %, mean over the folds of the mean over the seeds; which = 'val' or 'test'."""
        d, k = self.layers[(model, pool)], 0 if which == "val" else 1
        per_fold = [np.mean([v[k] for (f, _), v in d.items() if f == fold], axis=0) for fold in range(N_FOLDS)]
        return np.mean(per_fold, axis=0) * 100

    # ------------------------------------------------------------------------- pooled predictions
    def recall(self, cfg, cond="clean"):
        C = self.conf[(cfg, cond)]
        return np.diag(C) / C.sum(1) * 100

    def row_pct(self, cfg, cond, true, pred):
        C = self.conf[(cfg, cond)]
        i, j = self.classes.index(true), self.classes.index(pred)
        return float(C[i, j] / C[i].sum() * 100)

    def pooled(self, cfg, cond="clean"):
        """Pooled UAR, accuracy and macro F1, %, and the 95% bootstrap interval of the UAR."""
        m = metrics_from_conf(self.conf[(cfg, cond)].astype(int))
        bs = boot_uar([self.spk_conf[(cfg, cond)]])[0]
        return dict(uar=100 * m["uar"], lo=100 * float(np.percentile(bs, 2.5)), hi=100 * float(np.percentile(bs, 97.5)),
                    acc=100 * m["acc"], macro_f1=100 * m["macro_f1"])

    def pooled_uar(self, cfg, cond="clean"):
        return float(self.recall(cfg, cond).mean())

    def pair(self, a, b, cond="clean"):
        """Paired difference of the pooled UAR, a minus b, in percentage points: (difference, low, high, the interval
        excludes zero). Both sides are computed on the same resamples of the speakers."""
        ba, bb = boot_uar([self.spk_conf[(a, cond)], self.spk_conf[(b, cond)]])
        lo, hi = np.percentile(ba - bb, [2.5, 97.5])
        return self.pooled_uar(a, cond) - self.pooled_uar(b, cond), 100 * float(lo), 100 * float(hi), bool(lo > 0 or hi < 0)


def main():
    R = Results(sys.argv[1])
    env = R.info["environment"]
    print(f"run: job {env['slurm_job']} on {env['host']} ({env['gpu']}), code {env['code_sha256'][:12]}, "
          f"complete: {R.info['complete']}, errors: {len(R.info['errors'])}")
    print(f"configurations: {len(R.config)}; runs: {sum(len(v) for v in R.runs.values())}")
    for k in ("mfcc", "wavlm"):
        if k in R.fin:
            m, s = R.ms(R.fin[k])
            print(f"finalist {k}: {R.fin[k]}  UAR {m:.1f} ± {s:.1f} %  (validation {R.valm(R.fin[k]):.1f} %)")
    if "mfcc" in R.fin and "wavlm" in R.fin:
        for cond in sorted({c for _, c in R.runs if (R.fin["wavlm"], c) in R.spk_conf}, key=lambda c: (c != "clean", c)):
            d, lo, hi, _ = R.pair(R.fin["wavlm"], R.fin["mfcc"], cond)
            print(f"  {cond:8s} WavLM - MFCC: {d:+.1f} pp [{lo:+.1f}, {hi:+.1f}]")


if __name__ == "__main__":
    main()
