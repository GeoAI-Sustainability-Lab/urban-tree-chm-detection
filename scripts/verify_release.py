"""Release checks: required files, data integrity, licence boundaries and wording of the documentation."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = ["wellington", "christchurch", "camden2018", "camden2020", "amsterdam", "paris", "lyon", "bordeaux", "lacounty"]
NO_HEIGHT = {"amsterdam", "lacounty"}


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def main() -> None:
    failures: list[str] = []
    for name in ("README.md", "LICENSE", "DATA_LICENSE.md", "CITATION.cff", ".zenodo.json", "pyproject.toml", "expected/results.json",
                 "register/verified_facts.json", "data/als/acquisitions.json", "data/crown/crown_function_by_city.json",
                 "tables/README.md", "analysis/README.md", "register/figure_values/INDEX.md", "CHANGELOG.md"):
        if not (ROOT / name).is_file():
            failures.append(f"Missing {name}")

    reg = json.loads((ROOT / "register" / "verified_facts.json").read_text(encoding="utf-8"))["facts"]
    if len(reg) != 88:
        failures.append(f"Register holds {len(reg)} facts, expected 88")
    for key in ("S1.summary", "S16a.author", "S25.als", "S26.crown_tree"):
        if key not in reg:
            failures.append(f"Register lacks {key}")

    columns = ["tree_idx", "height_m", "v1_max5", "v2_max5", "far5", "als_max6", "als_max10"]
    n_sampled = 0
    for run in RUNS:
        path = ROOT / "data" / "als" / "trees" / f"{run}.csv.gz"
        if not path.is_file():
            failures.append(f"Missing LiDAR table {run}")
            continue
        df = pd.read_csv(path)
        if list(df.columns) != columns:
            failures.append(f"Columns of {run}: {list(df.columns)}")
        if df["tree_idx"].duplicated().any():
            failures.append(f"Duplicate tree_idx in {run}")
        if run in NO_HEIGHT and df["height_m"].notna().any():
            failures.append(f"Inventory heights present in {run}")
        if not (ROOT / "data" / "als" / "tiles" / f"{run}.jsonl").is_file() and run != "lacounty":
            failures.append(f"Missing tile list {run}")
        if run != "camden2020":
            n_sampled += int(df["als_max6"].notna().sum())
    if n_sampled != 595714:
        failures.append(f"LiDAR-sampled trees {n_sampled}, expected 595714")

    cells = pd.read_csv(ROOT / "data" / "streetview" / "cells.csv", dtype=str)
    if len(cells) != 600 or cells["code"].duplicated().any():
        failures.append("Street-level cells are not 600 unique codes")
    for f in (ROOT / "data" / "streetview").glob("*.csv"):
        head = f.read_text(encoding="utf-8").split("\n", 1)[0]
        if re.search(r"\b(lon|lat|x3857|y3857|note)\b", head):
            failures.append(f"Coordinates or notes in {f.name}")

    prohibited = {".tif", ".tiff", ".laz", ".las", ".shp", ".dbf", ".shx", ".jpg", ".jpeg", ".parquet"}
    for path in ROOT.rglob("*"):
        rel = path.relative_to(ROOT)
        if any(part in {".git", ".venv"} for part in rel.parts) or not path.is_file():
            continue
        if path.suffix.lower() in prohibited:
            failures.append(f"Source raster, point cloud, vector or image file present: {rel}")
        if path.stat().st_size >= 100_000_000:
            failures.append(f"GitHub file limit exceeded: {rel}")

    for path in list(ROOT.rglob("*.md")) + [ROOT / "CITATION.cff", ROOT / ".zenodo.json"]:
        text = path.read_text(encoding="utf-8")
        for pattern in (r"submission", r"target journal", r"Remote Sensing of Environment", r"[A-Z]:\\", r"/home/", r"/mnt/"):
            if re.search(pattern, text, flags=re.IGNORECASE):
                failures.append(f"{path.name} contains '{pattern}'")
    secret = re.compile(r"MLY\|\d+\||access_token\s*=\s*['\"][A-Za-z0-9]|[A-Z]:[\\\\/]|/home/|/mnt/|/root/")
    for path in list((ROOT / "analysis").rglob("*")) + list((ROOT / "tables").rglob("*.csv")) + list((ROOT / "register").rglob("*.json")):
        if path.is_file() and secret.search(path.read_text(encoding="utf-8", errors="ignore")):
            failures.append(f"Workspace path or credential pattern in {path.relative_to(ROOT)}")
    for n in [f"D{i}" for i in range(1, 10)]:
        if not (ROOT / "tables" / "data_S1" / f"Table_{n}.csv").is_file():
            failures.append(f"Missing tables/data_S1/Table_{n}.csv")
    for n in [f"S{i}" for i in range(1, 8)]:
        if not (ROOT / "tables" / "supplementary" / f"Table_{n}.csv").is_file():
            failures.append(f"Missing tables/supplementary/Table_{n}.csv")
    meta = json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))
    if [c["name"] for c in meta["creators"]] != ["Hsu, Yu-Chun"]:
        failures.append("Zenodo creators must list only Hsu, Yu-Chun")
    cff = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    if cff.count("family-names:") != 1:
        failures.append("CITATION.cff must list a single author")

    manifest = ROOT / "MANIFEST.sha256"
    if manifest.is_file():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            h, rel = line.split("  ", 1)
            p = ROOT / rel
            if not p.is_file() or digest(p) != h:
                failures.append(f"Manifest mismatch: {rel}")
    else:
        failures.append("Missing MANIFEST.sha256")

    if failures:
        print(f"{len(failures)} release checks failed")
        for f in failures:
            print("  " + f)
        raise SystemExit(1)
    print("Release checks passed")


if __name__ == "__main__":
    main()
