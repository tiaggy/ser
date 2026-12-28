"""Entry point: preparation of the data and the models, then the steps in order. The results are written as files.

    python -m ser.run prepare     download and check everything, then stop
    python -m ser.run             run all experiments; the results go to the folder SER_OUT
"""
import json
import os
import sys
import traceback
import warnings

import torch

from . import data
from .data import build_data, check_folds, make_folds
from .downloads import prepare_crema, prepare_demo, prepare_models, prepare_ravdess
from .experiments import guarded, step_e0, step_e1, step_e2, step_e3
from .features import MODELS
from .output import write_results
from .results import FINAL, HP, PARAMS, RUNS, STAGE, VAL
from .runtime import DEV, OUT, WORK, log
from .settings import WAVLM


def save(final=False):
    """Write the result files. They are written after every step, so a run that is cut short keeps what it has."""
    try:
        write_results(final)
    except Exception:  # never lose a finished run to a bug in the output: dump the raw runs into the log instead
        log(f"WRITING THE RESULTS FAILED:\n{traceback.format_exc()}")
        if final:
            print(json.dumps(dict(runs=RUNS, val=VAL, hp=HP, params=PARAMS, final=FINAL, stage=STAGE), default=str), flush=True)


def main(mode="run"):
    log(f"mode={mode} work={WORK} device={DEV}")
    cfiles = prepare_crema()
    demo = prepare_demo()
    rfiles = prepare_ravdess()
    MODELS.update(prepare_models())
    log(f"CREMA-D wav: {len(cfiles)}, demographics: {len(demo)} actors, RAVDESS wav: {len(rfiles)}, models: "
        + ", ".join(f"{k}@{v['revision'][:10]}" for k, v in MODELS.items()))
    if mode == "prepare":
        log("prepare finished - now submit: sbatch ser_thesis.sh")
        return
    os.environ["HF_HUB_OFFLINE"] = "1"
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.cuda.is_available():
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    warnings.simplefilter("default", UserWarning)

    log("loading audio")
    build_data(cfiles, demo, rfiles)
    make_folds()
    check_folds()
    log(f"CREMA-D used {len(data.ITEMS)}, RAVDESS used {len(data.RAV)}; fold check passed")

    step_e0()
    save()
    guarded("E1", step_e1)
    save()
    for k in WAVLM:
        guarded(f"E2 {k}", lambda k=k: step_e2(k))
        save()
    guarded("E3", step_e3)
    save(final=True)
    log(f"finished; the results are in {OUT}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "run")
