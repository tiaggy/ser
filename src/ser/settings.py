"""Settings: every constant that defines the data, the protocol, the models and the experiments."""
import os
import re

# ----------------------------------------------------------------------------- data
CLASSES = ["ANG", "DIS", "FEA", "HAP", "NEU", "SAD"]
CLASS_NAMES = ["anger", "disgust", "fear", "happy", "neutral", "sad"]
RAV_MAP = {"01": "NEU", "03": "HAP", "04": "SAD", "05": "ANG", "06": "FEA", "07": "DIS"}
SR = 16000
KAGGLE_CREMA = "ejlok1/cremad/versions/1"
RAVDESS_ZIP_MD5 = "bc696df654c87fed845eb13823edef8a"
CREMA_RE = re.compile(r"^(\d{4})_([A-Z]{3})_([A-Z]{3})_([A-Z]{2})\.wav$")
WAVLM = {"wavlm_base": "microsoft/wavlm-base", "wavlm_large": "microsoft/wavlm-large"}
WAVLM_REV = {"wavlm_base": "efa81aae7ff777e464159e0f877d54eac5b84f81",
             "wavlm_large": "c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c"}

# ----------------------------------------------------------------------------- protocol
N_FOLDS = 5
SPLIT_SEED = 1234
VAL_FRAC = 0.15
SEEDS = [0, 1, 2]
SNRS = [20, 10, 5, 0]
NOISE_SEED = 777
CONDS = ["clean"] + [f"snr{s}" for s in SNRS] + ["ravdess"]
EVAL_CONDS = CONDS                                                     # E3: clean, 20/10/5/0 dB, RAVDESS
BOOT_B, BOOT_SEED = 2000, 99
TIME_BUDGET_S = float(os.environ.get("SER_BUDGET_H", "7.3")) * 3600   # later steps are skipped, the report is always written

# ----------------------------------------------------------------------------- features and training
MFCC_KW = dict(n_mfcc=40, n_fft=512, win_length=400, hop_length=160, n_mels=64, fmin=0.0, fmax=8000.0)
LIN = dict(lr=1e-3, weight_decay=1e-4, batch=128, max_epochs=200, patience=20)
SEQ = dict(weight_decay=1e-4, batch=64, max_epochs=100, patience=15, clip=5.0, lr_grid=[1e-3, 3e-4], dropout=0.3)
WARMUP_EPOCHS = {"transformer": 3}
SVM_C = [0.1, 1.0, 10.0, 100.0]
SVM_GAMMA = [0.003, 0.01, 0.03]
FRAME_ATT_HIDDEN = 128
WAVLM_CONV = [(10, 5), (3, 2), (3, 2), (3, 2), (3, 2), (2, 2), (2, 2)]  # (kernel, stride) of the WavLM CNN encoder

# ----------------------------------------------------------------------------- experiments
E0_MODELS = [("linear", "meanstd"), ("svm", "meanstd"), ("cnn1d", "mean"), ("bilstm", "attn"),
             ("cnn_bilstm", "attn"), ("transformer", "mean")]          # (architecture, its usual pooling)
E1_POOLS = ["last", "mean", "max", "meanstd", "attn", "attnstats"]
E2_FREE = ["mean", "std", "max", "meanstd", "meanstdmax"]
E2_MODES = ["last", "valbest", "wsum"]
E2_LEARNED = ["attn", "attnstats"]

POOL_TEXT = {
    "last": "last state: forward LSTM state at the last frame + backward state at the first frame (no pooling)",
    "mean": "mean over frames", "max": "maximum over frames", "std": "standard deviation over frames",
    "meanstd": "[mean, std] over frames (statistics pooling, Snyder et al. 2018)",
    "meanstdmax": "[mean, std, max] over frames",
    "attn": "attention-weighted mean (Mirsamadi et al. 2017)",
    "attnstats": "attention-weighted [mean, std] (attentive statistics pooling, Okabe et al. 2018)",
}
ARCH_TEXT = {
    "linear": "linear layer on [mean, std] of MFCC over time",
    "svm": "SVM, RBF kernel, on standardised [mean, std] of MFCC; C x gamma grid chosen per fold on validation UAR",
    "cnn1d": "1D-CNN: 3 conv blocks (64,128,128; k=5,5,3; BN+ReLU; max-pool 2 after blocks 1-2)",
    "bilstm": "1-layer BiLSTM (128 per direction) on MFCC frames",
    "cnn_bilstm": "2 conv blocks (64,128; k=5; BN+ReLU+max-pool 2), then the 1-layer BiLSTM (128 per direction)",
    "transformer": "conv subsampling x2 to d=128, sinusoidal positions, 2 pre-LN Transformer layers (4 heads, FF 256, dropout 0.1)",
}
