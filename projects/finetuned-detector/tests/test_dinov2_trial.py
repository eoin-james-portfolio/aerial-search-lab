"""DINOv2's trial: the length it picks, its stop line and what it refuses (#442)."""

import importlib.util
import json
from pathlib import Path

import pytest

TOOLS = Path(__file__).parents[3] / "tools"
DINO = "fasterrcnn_dinov2_small"
TRIALS = [(p, s) for p in ("Carnation", "Baker") for s in (7, 8, 9)]


@pytest.fixture
def tool(monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    path = TOOLS / "dinov2_trial.py"
    spec = importlib.util.spec_from_file_location("dinov2_trial", path)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "people_found", lambda _, run, __: run["score"])
    monkeypatch.setattr(module, "settings", lambda run: run["commit"])
    return module


def write(folder: Path, arch: str, steps: int, score: float, **change) -> None:
    for place, seed in TRIALS:
        recipe = {"arch": arch, "steps": steps}
        config = {"camera": "rgb", "labels": "few", "recipe": recipe}
        run: dict = {"status": "completed", "dirty": "", "commit_on_main": True}
        run |= {"scratch": arch == DINO, "commit": arch, "config": config}
        run |= {"fold": place, "seed": seed, "score": score}
        one = folder / f"{steps}-{place}-{seed}"
        one.mkdir(parents=True)
        (one / "run.json").write_text(json.dumps(run | change))


def trial(tool, folder: Path, scores: tuple[float, float, float]) -> str:
    write(folder / "old", "small", 300, 50)
    for steps, score in zip((300, 1000, 3000), scores, strict=True):
        write(folder / "new", DINO, steps, score)
    before = tool.read(folder / "old", "rgb", folder, dinov2=False)
    return tool.report(before, tool.read(folder / "new", "rgb", folder, dinov2=True))


@pytest.mark.parametrize(
    ("scores", "end"),
    [
        ((52, 56, 56.5), "1000 steps chosen, +6.00 per 100: go on to the full score"),
        ((40, 45, 50), "3000 steps chosen, +0.00 per 100: stop line met: no more"),
        ((49.5, 50.2, 49), "300 steps chosen, -0.50 per 100: stop line met: no more"),
    ],
)
def test_the_chosen_length_decides_whether_to_go_on(tool, tmp_path, scores, end):
    assert end in trial(tool, tmp_path, scores)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"dirty": " M x"}, "not a clean"),
        ({"commit_on_main": False}, "not a clean"),
        ({"commit": "other"}, "other settings"),
    ],
)
def test_runs_that_do_not_belong_are_refused(tool, tmp_path, change, message):
    write(tmp_path, DINO, 1000, 50)
    write(tmp_path, DINO, 300, 50, **change)
    with pytest.raises(SystemExit, match=message):
        tool.read(tmp_path, "rgb", tmp_path, dinov2=True)


def test_a_missing_length_or_the_other_detector_is_refused(tool, tmp_path):
    write(tmp_path, DINO, 300, 50)
    with pytest.raises(SystemExit, match="missing"):
        tool.read(tmp_path, "rgb", tmp_path, dinov2=True)
    with pytest.raises(SystemExit, match="other detector"):
        tool.read(tmp_path, "rgb", tmp_path, dinov2=False)
