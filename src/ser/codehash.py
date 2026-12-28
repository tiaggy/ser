"""One SHA-256 over the Python sources of this package. Every run report prints it.

    python src/ser/codehash.py
"""
import glob
import hashlib
import os


def code_sha256():
    """Hash over (file name, hash of the file content) of every .py file of the package, in name order."""
    h = hashlib.sha256()
    for p in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "*.py"))):
        with open(p, "rb") as f:
            h.update(f"{os.path.basename(p)}:{hashlib.sha256(f.read()).hexdigest()}\n".encode())
    return h.hexdigest()


if __name__ == "__main__":
    print(code_sha256())
