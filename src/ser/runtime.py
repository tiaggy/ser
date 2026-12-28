"""State of one run: work folders, device, clock, log, and the information that is written to run.json."""
import os
import sys
import time
import warnings

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # has to be set before torch is imported
sys.stdout.reconfigure(encoding="utf-8")                      # the report has non-ASCII characters
sys.stderr.reconfigure(encoding="utf-8")

import torch

WORK = os.environ.get("SER_WORK") or os.path.expanduser("~/ser_bp")   # the launcher sets SER_WORK
DATA = os.path.join(WORK, "data")
CACHE = os.path.join(WORK, "cache")
OUT = os.environ.get("SER_OUT") or os.path.join(os.getcwd(), "ser_thesis_results")   # folder for the result files
os.makedirs(DATA, exist_ok=True)
os.makedirs(CACHE, exist_ok=True)
os.environ.setdefault("KAGGLEHUB_CACHE", os.path.join(DATA, "kagglehub"))

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
T0 = time.time()
INFO = dict(encoders={}, errors=[], timing={})
DET_WARN = set()
_show_warning = warnings.showwarning


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def _record_warning(message, category, filename, lineno, file=None, line=None):
    text = str(message)
    if "deterministic" in text:
        DET_WARN.add(text.split(".")[0][:160])
    _show_warning(message, category, filename, lineno, file, line)


warnings.showwarning = _record_warning
