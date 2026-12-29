"""Compares every file with the SHA-256 values in MANIFEST.sha256."""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
bad = []
lines = (ROOT / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines()
for line in lines:
    value, name = line.split("  ", 1)
    path = ROOT / name
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != value:
        bad.append(name)
print(f"{len(lines) - len(bad)} of {len(lines)} files agree with the manifest", *bad, sep="\n")
sys.exit(bool(bad))
