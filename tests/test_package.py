"""Tests for the packaging script.

The archive is what leaves the project, so the tests pin what must be inside
(source, tests, Makefile, a manifest) and what must never be (git, caches, the
virtualenv, a previously built archive).
"""

from __future__ import annotations

import zipfile

import pytest

from scripts import package


def test_collect_excludes_caches_and_git():
    files = [p.as_posix() for p in package.collect(include_data=False)]
    assert "README.md" in files
    assert "src/uplift.py" in files
    assert "tests/test_uplift.py" in files
    assert not any(f.startswith(".git/") for f in files)
    assert not any("__pycache__" in f for f in files)
    assert not any(f.startswith("dist/") for f in files)
    assert not any(f.endswith(".pyc") for f in files)


def test_collect_leaves_the_raw_data_out_when_asked():
    files = [p.as_posix() for p in package.collect(include_data=False)]
    assert "data/raw/hillstrom.csv" not in files
    assert "data/raw/hillstrom.csv.gz" not in files
    assert "data/raw/.gitkeep" in files


def test_collect_takes_the_raw_data_in_when_it_is_on_disk():
    candidates = ("data/raw/hillstrom.csv", "data/raw/hillstrom.csv.gz")
    present = [rel for rel in candidates if (package.ROOT / rel).exists()]
    if not present:
        pytest.skip("raw data not on disk")
    files = [p.as_posix() for p in package.collect(include_data=True)]
    for rel in present:
        assert rel in files


def test_zip_holds_every_collected_file_and_a_manifest(tmp_path):
    out = package.build(include_data=False, out=tmp_path / "pkg.zip")
    name = f"{package.project_name()}-{package.project_version()}"

    with zipfile.ZipFile(out) as zf:
        names = zf.namelist()
        assert all(n.startswith(f"{name}/") for n in names)
        assert f"{name}/MANIFEST.txt" in names
        assert f"{name}/Makefile" in names
        assert f"{name}/src/uplift.py" in names

        manifest = zf.read(f"{name}/MANIFEST.txt").decode("utf-8")
        assert "src/uplift.py" in manifest

        for rel in package.collect(include_data=False):
            assert f"{name}/{rel.as_posix()}" in names


def test_manifest_rows_have_size_and_hash(tmp_path):
    out = package.build(include_data=False, out=tmp_path / "pkg.zip")
    name = f"{package.project_name()}-{package.project_version()}"
    with zipfile.ZipFile(out) as zf:
        manifest = zf.read(f"{name}/MANIFEST.txt").decode("utf-8")

    row = next(line for line in manifest.splitlines() if line.endswith("Makefile"))
    parts = row.split()
    assert int(parts[0]) > 0
    assert len(parts[1]) == 64
    assert parts[-1] == "Makefile"


def test_packaging_is_reproducible_in_content(tmp_path):
    """Two builds differ only in the manifest's date line."""
    a = package.build(include_data=False, out=tmp_path / "a.zip")
    b = package.build(include_data=False, out=tmp_path / "b.zip")
    with zipfile.ZipFile(a) as za, zipfile.ZipFile(b) as zb:
        assert za.namelist() == zb.namelist()
        for n in za.namelist():
            if n.endswith("MANIFEST.txt"):
                continue
            assert za.read(n) == zb.read(n)
