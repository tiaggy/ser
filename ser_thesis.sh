#!/usr/bin/env bash
#SBATCH --job-name=ser_thesis
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=ser_thesis_%j.txt
#
# ser_thesis.sh - the experiments of the thesis, steps E0-E3. The Python code is the package src/ser.
# This launcher prepares the environment (pinned packages) and runs "python -m ser.run".
# The steps, the result files and the settings are described in README.md.
# Submit it from inside this folder, or point SER_SRC at the src folder.
#
# Every experiment of the thesis: speaker-independent SER on CREMA-D
# (5 speaker folds x 3 seeds), RAVDESS as an unseen corpus, additive white noise.
#
#   E0  MFCC architectures (global normalisation): linear, SVM-RBF, 1D-CNN, BiLSTM, CNN-BiLSTM, Transformer
#   E1  pooling for the best MFCC sequence model of E0: last state, mean, max, mean+std, attention, attentive stats
#   E2  frozen WavLM base/large: pooling (mean, std, max, mean+std, mean+std+max) x layer (last, valbest, learned
#       weighted sum) with a linear head, plus learned attention / attentive-statistics pooling heads
#   E3  the two finalists (best MFCC of E0+E1, best WavLM of E2, both chosen on validation UAR): noise 20/10/5/0 dB
#       and RAVDESS, evaluated with the very models trained above (no retraining)
#
#   bash ser_thesis.sh --prepare   login node: venv, packages, CREMA-D, RAVDESS, WavLM checkpoints
#   sbatch ser_thesis.sh           GPU node: runs everything -> the folder ser_thesis_<jobid>/ with the results
#                                  (CSV files and run.json) and the log ser_thesis_<jobid>.txt
#   bash ser_thesis.sh             without SLURM            -> ser_thesis_local_<time>/ and ser_thesis_local_<time>.txt
# $WORK (default ~/ser_bp) keeps the environment, the data and the feature cache, so a later run downloads nothing twice.
set -euo pipefail

WORK="${SER_WORK:-$HOME/ser_bp}"
MODE="run"
[ "${1:-}" = "--prepare" ] && MODE="prepare"
SELF="$(readlink -f "${BASH_SOURCE[0]}")"

# The log and the folder with the results get the same name, next to each other in the folder the run was started from.
RUN_NAME="ser_thesis_${SLURM_JOB_ID:-local_$(date +%Y%m%d_%H%M%S)}"
RUN_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
if [ "$MODE" = "run" ] && [ -z "${SLURM_JOB_ID:-}" ]; then
  exec > >(tee "$RUN_DIR/$RUN_NAME.txt") 2>&1
fi

mkdir -p "$WORK/data" "$WORK/cache" "$WORK/hf" "$WORK/numba"
export HF_HOME="$WORK/hf" NUMBA_CACHE_DIR="$WORK/numba" PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export CUBLAS_WORKSPACE_CONFIG=":4096:8" PYTHONHASHSEED=0 PIP_DISABLE_PIP_VERSION_CHECK=1

echo "=== ser_thesis.sh mode=$MODE host=$(hostname) date=$(date -Is) job=${SLURM_JOB_ID:-none} work=$WORK"
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv 2>&1 || true

# Full lock (Linux x86_64, Python 3.11), resolved once; installed with --no-deps so nothing else is pulled in.
LOCK="audioread==3.1.0 certifi==2026.10.23 cffi==2.1.1 charset-normalizer==3.5.2 cloudpickle==3.1.2
decorator==5.3.1 filelock==4.2.6 fsspec==2026.9.0 huggingface-hub==0.26.2 idna==3.20 jinja2==3.1.6
joblib==1.6.0 kagglehub==0.3.13 lazy-loader==0.6 librosa==0.10.2.post1 llvmlite==0.50.0 markupsafe==3.0.4
mpmath==1.3.0 msgpack==1.2.4 narwhals==2.28.0 networkx==3.6.1 numba==0.68.1 numpy==1.26.4
nvidia-cublas-cu12==12.4.5.8 nvidia-cuda-cupti-cu12==12.4.127 nvidia-cuda-nvrtc-cu12==12.4.127
nvidia-cuda-runtime-cu12==12.4.127 nvidia-cudnn-cu12==9.1.0.70 nvidia-cufft-cu12==11.2.1.3
nvidia-curand-cu12==10.3.5.147 nvidia-cusolver-cu12==11.6.1.9 nvidia-cusparse-cu12==12.3.1.170
nvidia-nccl-cu12==2.21.5 nvidia-nvjitlink-cu12==12.4.127 nvidia-nvtx-cu12==12.4.127 packaging==26.3
platformdirs==4.14.3 pooch==1.9.0 pycparser==3.12 pyyaml==6.0.3 regex==2026.9.29 requests==2.34.2
safetensors==0.8.0 scikit-learn==1.9.1 scipy==1.13.1 soundfile==0.12.1 soxr==1.1.0 sympy==1.13.1
threadpoolctl==3.7.0 tokenizers==0.20.3 torch==2.5.1 tqdm==4.70.1 transformers==4.46.3 triton==3.1.0
typing-extensions==4.16.0 urllib3==2.8.0"
# Portable Python inside $WORK (home is shared by all nodes), so compute nodes do not need a system python3.11.
UV_VERSION="0.11.31"
UV_SHA256="8cc1cd82d434ec565376f98bd938d4b715b5791a80ff2d3aa78821cf85091b4b"
PY_VERSION="3.11.15"
export UV_PYTHON_INSTALL_DIR="$WORK/python" UV_CACHE_DIR="$WORK/uv_cache" UV_NO_CONFIG=1
UV="$WORK/bin/uv"
if [ ! -x "$UV" ] || [ "$("$UV" --version 2>/dev/null | awk '{print $2}')" != "$UV_VERSION" ]; then
  echo "=== installing uv $UV_VERSION into $WORK/bin"
  mkdir -p "$WORK/bin"
  curl -fsSL -o "$WORK/bin/uv.tar.gz" \
    "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-x86_64-unknown-linux-gnu.tar.gz"
  echo "$UV_SHA256  $WORK/bin/uv.tar.gz" | sha256sum -c -
  tar -xzf "$WORK/bin/uv.tar.gz" -C "$WORK/bin" --strip-components=1
  rm -f "$WORK/bin/uv.tar.gz"
fi

LOCK_ID="$(printf '%s %s' "uv-python-$PY_VERSION" "$LOCK" | sha256sum | cut -c1-16)"
VPY="$WORK/venv/bin/python"
if [ "$(cat "$WORK/venv/.lock_id" 2>/dev/null)" != "$LOCK_ID" ] || ! "$VPY" -c "import sys" 2>/dev/null; then
  echo "=== creating venv with portable Python $PY_VERSION and installing the locked packages ($LOCK_ID)"
  rm -rf "$WORK/venv"
  "$UV" python install "$PY_VERSION"
  "$UV" venv --seed --python "$PY_VERSION" --managed-python "$WORK/venv"
  # shellcheck disable=SC2086
  "$UV" pip install --python "$VPY" --no-deps $LOCK
  "$VPY" -m pip check
  echo "$LOCK_ID" > "$WORK/venv/.lock_id"
fi
export SER_LOCK_ID="$LOCK_ID"


# Under sbatch the script itself is copied to a spool folder, so src/ is looked for in the folder the job was
# submitted from; without SLURM it is the folder of this file. SER_SRC overrides both.
SRC_DIR="${SER_SRC:-${SLURM_SUBMIT_DIR:-$(dirname "$SELF")}/src}"
[ -f "$SRC_DIR/ser/run.py" ] || SRC_DIR="$(dirname "$SELF")/src"
if [ ! -f "$SRC_DIR/ser/run.py" ]; then
  echo "src/ser/run.py not found: run or submit this script from inside its folder, or set SER_SRC=/path/to/src"
  exit 1
fi
# The package reads the work folder from SER_WORK and writes the results to SER_OUT. PYTHONPATH also lets the joblib worker processes import it.
export SER_WORK="$WORK" PYTHONPATH="$SRC_DIR${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
export SER_OUT="${SER_OUT:-$RUN_DIR/$RUN_NAME}"       # the result files of this run
"$VPY" -m ser.run "$MODE"
exit $?

