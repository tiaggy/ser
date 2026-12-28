"""Downloads: CREMA-D, its demographics table, RAVDESS and the WavLM checkpoints, with their checksums."""
import csv
import glob
import hashlib
import json
import os
import shutil
import time
import urllib.request
import zipfile

from .runtime import DATA, log
from .settings import CREMA_RE, KAGGLE_CREMA, RAVDESS_ZIP_MD5, WAVLM, WAVLM_REV


def http_get(url, dst, tries=3):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ser_thesis/1.0 (research script)"})
            with urllib.request.urlopen(req, timeout=300) as r, open(dst + ".part", "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            os.replace(dst + ".part", dst)
            return True
        except Exception as e:
            log(f"download failed ({i + 1}/{tries}) {url}: {e}")
            time.sleep(3)
    return False


def crema_files():
    roots = [os.environ.get("CREMA_DIR", ""), os.path.join(DATA, "crema"), os.environ["KAGGLEHUB_CACHE"]]
    out = {}
    for root in roots:
        if root and os.path.isdir(root):
            for p in glob.glob(os.path.join(root, "**", "*.wav"), recursive=True):
                b = os.path.basename(p)
                if CREMA_RE.match(b) and b not in out:
                    out[b] = p
    return out


def prepare_crema():
    files = crema_files()
    if len(files) >= 7400:
        return files
    try:
        import kagglehub
        log(f"CREMA-D: downloading from Kaggle ({KAGGLE_CREMA})")
        kagglehub.dataset_download(KAGGLE_CREMA)
    except Exception as e:
        log("CREMA-D: Kaggle download failed:", repr(e))
    files = crema_files()
    if len(files) >= 7400:
        return files
    log("CREMA-D: falling back to GitHub (CheyneyComputerScience/CREMA-D, git LFS)")
    api = "https://api.github.com/repos/CheyneyComputerScience/CREMA-D/git/trees/master?recursive=1"
    tree = json.load(urllib.request.urlopen(urllib.request.Request(api, headers={"User-Agent": "x"}), timeout=60))
    names = [os.path.basename(t["path"]) for t in tree["tree"]
             if t["path"].startswith("AudioWAV/") and t["path"].endswith(".wav")]
    dst = os.path.join(DATA, "crema", "AudioWAV")
    os.makedirs(dst, exist_ok=True)

    def get(n):
        d = os.path.join(dst, n)
        if not (os.path.exists(d) and os.path.getsize(d) > 1000):
            http_get("https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/master/AudioWAV/" + n, d)

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(get, names))
    files = crema_files()
    if len(files) < 7400:
        raise RuntimeError(f"CREMA-D incomplete ({len(files)} wav files). Put the AudioWAV folder in "
                           f"{os.path.join(DATA, 'crema')} or set CREMA_DIR, then rerun.")
    return files


def prepare_demo():
    p = os.path.join(DATA, "VideoDemographics.csv")
    if not os.path.exists(p):
        http_get("https://raw.githubusercontent.com/CheyneyComputerScience/CREMA-D/master/VideoDemographics.csv", p)
    demo = {}
    if os.path.exists(p):
        with open(p, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                sex = (row.get("Sex") or "").strip().lower()
                demo[str(row.get("ActorID", "")).strip()] = "F" if sex.startswith("f") else "M" if sex.startswith("m") else "U"
    return demo


def ravdess_files():
    return sorted(glob.glob(os.path.join(DATA, "ravdess", "**", "03-01-*.wav"), recursive=True))


def prepare_ravdess():
    files = ravdess_files()
    if len(files) >= 1440:
        return files
    root = os.path.join(DATA, "ravdess")
    os.makedirs(root, exist_ok=True)
    z = os.path.join(root, "Audio_Speech_Actors_01-24.zip")
    if not os.path.exists(z):
        log("RAVDESS: downloading from Zenodo (record 1188976)")
        if not http_get("https://zenodo.org/api/records/1188976/files/Audio_Speech_Actors_01-24.zip/content", z):
            raise RuntimeError("RAVDESS download failed")
    md5 = hashlib.md5()
    with open(z, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            md5.update(chunk)
    if md5.hexdigest() != RAVDESS_ZIP_MD5:
        os.remove(z)
        raise RuntimeError(f"RAVDESS zip md5 {md5.hexdigest()} != Zenodo md5 {RAVDESS_ZIP_MD5}; deleted, rerun")
    log(f"RAVDESS: zip md5 matches Zenodo ({RAVDESS_ZIP_MD5})")
    try:
        with zipfile.ZipFile(z) as zf:
            zf.extractall(root)
    except zipfile.BadZipFile:
        os.remove(z)
        raise RuntimeError("RAVDESS zip was corrupt and has been deleted; rerun")
    return ravdess_files()


def prepare_models():
    from huggingface_hub import snapshot_download
    out = {}
    for key, rid in WAVLM.items():
        rev = WAVLM_REV[key]
        try:
            p = snapshot_download(rid, revision=rev, local_files_only=True)
        except Exception:
            log(f"downloading {rid}@{rev}")
            p = snapshot_download(rid, revision=rev, allow_patterns=["*.json", "*.bin", "*.safetensors", "*.txt"])
        if os.path.basename(p) != rev:
            raise RuntimeError(f"{rid}: got snapshot {os.path.basename(p)}, expected pinned revision {rev}")
        out[key] = dict(repo=rid, revision=rev, path=p)
    return out


def sha256_files(paths):
    """One hash over (file name, file content hash) of every file, in name order."""
    h = hashlib.sha256()
    for p in sorted(paths, key=os.path.basename):
        fh = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                fh.update(chunk)
        h.update(f"{os.path.basename(p)}:{fh.hexdigest()}\n".encode())
    return h.hexdigest()
