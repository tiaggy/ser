# Frozen WavLM against MFCC in speech emotion recognition for unseen speakers

The code of the experiments of a bachelor thesis at FIIT STU. It compares two representations of speech for
categorical speech emotion recognition under a speaker-independent protocol: MFCC with six classifiers, and the
hidden states of a frozen WavLM (Base and Large) with a light head. One command trains and evaluates every
configuration and writes the results as data files.

## What a run does

The models are trained on CREMA-D in five folds whose training, validation and test speakers do not overlap, with
three seeds. Every choice is made on the validation speakers.

| Step | Content |
|---|---|
| E0 | six classifiers on MFCC: linear head, SVM with an RBF kernel, 1D-CNN, BiLSTM, CNN-BiLSTM, Transformer |
| E1 | six kinds of pooling for the network that is best on validation in E0 |
| E2 | frozen WavLM Base and Large: three ways of choosing the layer (last, best on validation, weighted sum) and five statistics over time with a linear head, plus two heads with learned pooling |
| E3 | the two finalists (best on validation on each side) under white noise of 20, 10, 5 and 0 dB and on RAVDESS, with the models trained above |

## Requirements

A Linux x86-64 machine with an NVIDIA GPU, about 64 GB of RAM, and network access for the preparation. The run of the
thesis used one NVIDIA A100 with 40 GB of memory; GPUs with less memory were not tested. The working folder
(`SER_WORK`, `~/ser_bp` by default) receives the environment, both corpora, both WavLM models and the feature cache;
if the home folder has a small quota, point `SER_WORK` at another disk. The launcher
creates its own environment: it installs the `uv` manager at a fixed version, Python 3.11 and a pinned list of
packages (PyTorch 2.5.1, transformers 4.46.3, librosa 0.10.2, scikit-learn 1.9.1 and their dependencies).

The data and the models are not part of this repository. The launcher downloads them:

- CREMA-D from a Kaggle dataset, with the official GitHub repository as the fallback source;
- RAVDESS from Zenodo record 1188976 (the checksum of the archive is verified);
- WavLM Base and Large from Hugging Face at pinned revisions.

## Running

Work from inside this folder:

    bash ser_thesis.sh --prepare    # environment, data, WavLM checkpoints (needs the network)
    sbatch ser_thesis.sh            # all experiments as a SLURM job; add the account and partition of your cluster
    bash ser_thesis.sh              # the same without SLURM

A run leaves two things next to each other in the folder it was started from:

    ser_thesis_<jobid>.txt     the log
    ser_thesis_<jobid>/        the result files

Without SLURM both are named `ser_thesis_local_<time>`. On one NVIDIA A100 with 40 GB the run of the thesis took
6.5 hours.

The result folder appears after the first step, long before the end. A run has finished when its log ends with the
line `finished; the results are in ...`. It has succeeded if the list `errors` in `run.json` is empty
(`python -m ser.analysis` prints `errors: 0`): a step that fails or does not fit into the time budget is skipped, and
the run still finishes and writes the results of the other steps.

The time budget is 7.3 hours and the limit of the SLURM job is 8 hours, a small margin over the 6.5 hours on an
A100. On a slower GPU the last step (noise and RAVDESS) would be skipped, so raise both, for example
`SER_BUDGET_H=20 sbatch --time=24:00:00 ser_thesis.sh`; without SLURM only the variable is needed.

| Variable | Meaning |
|---|---|
| `SER_WORK` | the working folder with the environment, the data and the feature cache; `~/ser_bp` by default |
| `SER_OUT` | the folder for the result files, if the default one does not suit |
| `SER_BUDGET_H` | the time budget in hours, 7.3 by default; after it no new step is started, and the results obtained so far are kept |
| `CREMA_DIR` | a folder with an already downloaded CREMA-D |
| `SER_SRC` | the folder `src`, if the job is not submitted from this folder |

## The result files

| File | One row is | Columns |
|---|---|---|
| `e0_metrics.csv` ... `e3_metrics.csv` | a configuration, condition, fold and seed | `acc`, `uar`, `macro_p`, `macro_r`, `macro_f1`, `uar_F`, `uar_M` (fractions) |
| `configs.csv` | a configuration | step, kind, representation, architecture, layer mode, pooling, trainable parameters, finalist, description |
| `validation.csv` | a configuration, fold and seed | validation UAR, epochs, chosen layer |
| `hyperparameters.csv` | a configuration and fold | learning rate, SVM C and gamma, layer chosen on validation |
| `layers.csv` | a WavLM model, pooling, fold, seed and layer | validation and test UAR of a linear head on that layer |
| `layer_weights.csv` | a weighted-sum configuration, fold, seed and layer | learned weight of the layer |
| `folds.csv` | a fold and speaker | gender, part (train, validation, test), number of recordings |
| `confusion_by_speaker.csv` | a configuration, condition and speaker | 36 counts, columns `<true>_<predicted>` |
| `run.json` | - | environment, package versions, code checksum, every setting, data checksums, fold check, finalists, time per step, errors |

A configuration is named `<features>/<layer mode or architecture>/<pooling>`. Folds are numbered from 0. The
conditions are `clean`, `snr20`, `snr10`, `snr5`, `snr0` and `ravdess`. Every run is in exactly one metrics file:
the file of the step that trained the configuration holds its clean runs, and `e3_metrics.csv` holds the runs of
the two finalists under noise and on RAVDESS. In `confusion_by_speaker.csv` a recording is predicted by the model
of the fold in which its speaker was a test speaker (RAVDESS: by all models), from the class probabilities
averaged over the seeds. The result files are written after every step, so a run that is cut short keeps what it
has.

## Reading the results

The code writes only data. The tables, the confidence intervals and the paired comparisons are computed from the
files afterwards, without a GPU:

    PYTHONPATH=src python -m ser.analysis ser_thesis_<jobid>      # a short summary

    from ser.analysis import Results
    R = Results("ser_thesis_<jobid>")
    R.ms("mfcc/cnn_bilstm/mean")                                   # UAR, mean and std over the folds, %
    R.pair("wavlm_large/valbest/meanstd", "mfcc/cnn_bilstm/mean")  # paired difference and its 95% interval

`ser.analysis` needs only numpy. The intervals are a bootstrap over speakers with 2,000 resamples and a fixed
seed; both sides of a paired difference use the same resamples.

## Figures

The figures of the thesis are drawn from the result files by one script, without a GPU:

    pip install matplotlib
    python tools/make_figures.py ser_thesis_<jobid> figures

It writes `layers`, `configs`, `stats`, `snr` and `confusion` as PDF and PNG into the folder `figures`. Every
plotted number is read from the result files with `ser.analysis`; nothing is typed in by hand. The figures of the
thesis were drawn with matplotlib 3.10.9 and the font Times New Roman (8 pt); with another font the lettering differs, the data
do not.

## Checksum of the code

A run records the SHA-256 of the files `src/ser/*.py` in `run.json` (field `environment.code_sha256`);
`python src/ser/codehash.py` prints it without running anything. The results of the thesis were produced by the
code with this checksum:

    387daf34e11c85e0c2ff5a61be46c5fa0b4dbd5503e4a639a5be0baa85a2de17

## Licence

The code in this repository is released under the MIT licence (file `LICENSE`). The corpora and the models are not
part of the repository and keep their own terms: CREMA-D is made available under the Open Database License, with its
contents under the Database Contents License; RAVDESS under CC BY-NC-SA 4.0; the WavLM models are published by
Microsoft on Hugging Face.

## Files

| File | Content |
|---|---|
| `ser_thesis.sh` | launcher: SLURM header, environment with pinned packages, `python -m ser.run` |
| `src/ser/settings.py` | every constant: classes, folds, seeds, noise levels, model revisions, hyperparameters, the lists of E0-E2 |
| `src/ser/runtime.py` | working and output folders, device, clock, log, information for `run.json` |
| `src/ser/downloads.py` | CREMA-D, RAVDESS and WavLM downloads and their checksums |
| `src/ser/data.py` | reading audio, adding noise, the corpora in memory, speaker-independent folds and their check |
| `src/ser/features.py` | MFCC and WavLM features (mean, std, max, frames of chosen layers), cached on disk |
| `src/ser/models.py` | pooling layer, networks on MFCC, head on WavLM frames |
| `src/ser/training.py` | linear heads, the weighted-sum head, the training loop, the choice of the learning rate |
| `src/ser/svm.py` | the SVM fit |
| `src/ser/metrics.py` | confusion matrix, UAR and the other metrics, bootstrap over speakers |
| `src/ser/results.py` | what each configuration is, its stored models, predictions and metrics, kept in memory during a run |
| `src/ser/evaluation.py` | prediction with the stored models on clean, noisy and RAVDESS data |
| `src/ser/experiments.py` | training of every configuration; steps E0, E1, E2, E3; the time budget |
| `src/ser/output.py` | writes the result files |
| `src/ser/run.py` | entry point: preparation, the steps in order, the result files after every step |
| `src/ser/analysis.py` | reads a results folder; fold statistics, bootstrap intervals, paired differences |
| `src/ser/codehash.py` | the SHA-256 of the sources |
| `tools/make_figures.py` | draws the figures of the thesis from a results folder (needs matplotlib) |
| `LICENSE` | the licence of the code (MIT) |
