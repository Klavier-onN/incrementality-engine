"""Build a single zip of the project, ready to hand to someone else.

The archive holds what makes the project run and be reviewed: source, SQL, docs,
tests, the report if it has been built, and the raw data if it is on disk. It
leaves out what a clone regenerates or what is machine-local: `.git`, caches,
virtualenvs, build output.

    python scripts/package.py                # dist/incrementality-engine-0.1.0.zip
    python scripts/package.py --no-data      # recipient runs `make data` instead
    python scripts/package.py --out a.zip

The zip contains a MANIFEST.txt with every file, its size and its sha256, so a
recipient can check the archive against what was sent.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import zipfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"

# A clone regenerates these, or they are machine-local.
EXCLUDE_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    "build",
    "dist",
    ".ipynb_checkpoints",
}
EXCLUDE_SUFFIXES = (".pyc", ".pyo")
EXCLUDE_NAMES = {".DS_Store"}


def project_version() -> str:
    """Read the version from pyproject.toml without needing tomllib (3.10 has none)."""
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', text, flags=re.MULTILINE)
    return match.group(1) if match else "0.0.0"


def project_name() -> str:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^name\s*=\s*"([^"]+)"', text, flags=re.MULTILINE)
    return match.group(1) if match else "project"


def collect(include_data: bool) -> list[Path]:
    """Every file to ship, sorted, as paths relative to the project root.

    Walks with os.walk and prunes excluded directories (``.git``, a virtualenv) so
    it never descends into them; rglob would visit every file in a venv first.
    """
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDE_DIRS)
        base = Path(dirpath)
        for name in filenames:
            rel = (base / name).relative_to(ROOT)
            if name in EXCLUDE_NAMES or rel.suffix in EXCLUDE_SUFFIXES:
                continue
            if rel.parts[:2] == ("data", "raw") and name != ".gitkeep":
                # The raw CSV is not version-controlled; ship it only when asked.
                if not include_data:
                    continue
            files.append(rel)
    return sorted(files, key=lambda p: p.as_posix())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_text(name: str, files: list[Path]) -> str:
    lines = [
        f"{name}",
        f"generated {date.today().isoformat()}",
        "",
        "How to run:",
        "  pip install -e '.[dev]'",
        "  make data      # only if data/raw/hillstrom.csv.gz is missing",
        "  make report    # reports/report.html",
        "  make test",
        "  make uplift    # fixed-seed uplift metrics",
        "",
        f"{len(files)} files:",
    ]
    total = 0
    for rel in files:
        size = (ROOT / rel).stat().st_size
        total += size
        lines.append(f"{size:>10}  {_sha256(ROOT / rel)}  {rel.as_posix()}")
    lines.append(f"{total:>10}  total bytes")
    return "\n".join(lines) + "\n"


def build(include_data: bool = True, out: Path | None = None) -> Path:
    name = f"{project_name()}-{project_version()}"
    out = out or DIST / f"{name}.zip"
    out.parent.mkdir(parents=True, exist_ok=True)

    files = collect(include_data)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel in files:
            zf.write(ROOT / rel, f"{name}/{rel.as_posix()}")
        zf.writestr(f"{name}/MANIFEST.txt", manifest_text(name, files))

    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a zip of the project.")
    parser.add_argument(
        "--out", default=None, help="output zip (default dist/<name>-<version>.zip)"
    )
    parser.add_argument(
        "--no-data",
        action="store_true",
        help="leave data/raw out of the archive (the recipient runs `make data`)",
    )
    args = parser.parse_args(argv)

    out = build(include_data=not args.no_data, out=Path(args.out) if args.out else None)
    print(f"wrote {out}  ({out.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
