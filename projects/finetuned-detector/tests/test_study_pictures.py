"""The unlabelled pictures DINOv2 studies, and their shares (#443)."""

import hashlib
import importlib.util
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import pytest

PATH = Path(__file__).parents[3] / "tools/study_pictures.py"


@pytest.fixture
def tool(monkeypatch):
    spec = importlib.util.spec_from_file_location("study_pictures", PATH)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "study_pictures", module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def heat(tool, tmp_path, monkeypatch):
    """Two WiSARD clips of 1 and 3 pictures, two POP flights, one other dataset."""
    names = ["a/1.jpg", "b/1.jpg", "b/2.jpg", "b/3.jpg"]
    records = [{"image": n, "collection_id": n[0]} for n in names]
    monkeypatch.setattr(tool, "load_unlabelled", lambda *_: records)
    folder = "pop/files/POP/{}/JPEGImages/"
    pop = [folder.format("train") + f"F1_{k}_30.5.JPG" for k in range(4)]
    pop += [folder.format("val") + "F12_0_30.5.JPG"]
    other = ["rgbtdroneperson/files/train/thermal/00001.jpg"]
    files = [tmp_path / "wisard" / n for n in names]
    files += [tmp_path / "public" / n for n in [*pop, *other]]
    for path in files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
    pins = {}
    for source, made in (("pop", pop), ("rgbtdroneperson", other)):
        names_hash = hashlib.sha256("\n".join(sorted(made)).encode()).hexdigest()
        was = tool.PUBLIC["thermal"][source]
        pins[source] = replace(was, count=len(made), names=names_hash)
    monkeypatch.setitem(tool.PUBLIC, "thermal", pins)
    roots = {"wisard": tmp_path / "wisard", "public": tmp_path / "public"}
    return lambda: tool.study_pictures("thermal", lists=tmp_path, **roots)


def test_the_shares_of_each_camera_add_up_to_one(tool):
    for camera, sources in tool.PUBLIC.items():
        total = tool.WISARD[camera] + sum(s.share for s in sources.values())
        assert total == pytest.approx(1)


def test_a_clip_counts_by_the_square_root_of_its_length(heat):
    clips: dict = defaultdict(float)
    for picture in heat():
        clips[picture.source, picture.clip] += picture.chance
    assert clips["wisard", "b"] == pytest.approx(3**0.5 * clips["wisard", "a"])
    assert clips["pop", "F1"] == pytest.approx(2 * clips["pop", "F12"])
    assert clips["pop", "F1"] + clips["pop", "F12"] == pytest.approx(0.45)
    assert sum(clips.values()) == pytest.approx(1)


def test_pictures_nobody_counted_are_refused(heat, tmp_path):
    folder = tmp_path / "public/pop/files/POP/train/JPEGImages"
    (folder / "F1_3_30.5.JPG").rename(folder / "F1_9_30.5.JPG")
    with pytest.raises(ValueError, match="pop: 5 pictures"):
        heat()


def test_a_missing_study_picture_is_an_error(heat, tmp_path):
    (tmp_path / "wisard/b/2.jpg").unlink()
    with pytest.raises(FileNotFoundError, match="1 study pictures"):
        heat()
