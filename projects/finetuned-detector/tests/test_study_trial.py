"""Milestone 4's small trial: the pass, the stop line and the refusals (#443)."""

import importlib.util
import json
from dataclasses import asdict
from pathlib import Path

import pytest
from finetuned_detector.study import Settings

TOOLS = Path(__file__).parents[3] / "tools"
STUDY = {"camera": "rgb", "batch": 32, "commit": "s"}
CHECKS = {300: 100, 1000: 200, 3000: 500}


@pytest.fixture
def tool(monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    path = TOOLS / "study_trial.py"
    spec = importlib.util.spec_from_file_location("study_trial", path)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    reader = module.read.__globals__
    monkeypatch.setitem(reader, "people_found", lambda _, run, __: run["score"])
    scope = reader["settings"].__globals__
    monkeypatch.setitem(scope, "code_of", lambda commit: commit)
    scope = reader["check_study"].__globals__
    monkeypatch.setitem(scope, "on_main", lambda commit: "dirty" not in commit)
    return module


def write(folder: Path, steps: int, score: float, edit=None, *, studied=False) -> None:
    """Six trials of one length; `edit` changes one trial's config by place and draw."""
    for place in ("Carnation", "Baker"):
        for seed in (7, 8, 9):
            recipe = {"arch": "fasterrcnn_dinov2_small", "steps": steps}
            recipe |= {"eval_every": CHECKS[steps], "batch_size": 8, "workers": 4}
            config: dict = {"camera": "rgb", "labels": "few", "tiling": {"overlap": 1}}
            config |= {"weights": "w", "recipe": recipe}
            if studied:
                study = {"seed": seed, "weights_sha256": f"w{seed}"}
                config["studied"] = STUDY | study | {"settings": asdict(Settings())}
            if edit:
                edit(config, place, seed)
            run: dict = {"status": "completed", "dirty": "", "commit_on_main": True}
            run |= {"scratch": True, "commit": "c", "fold": place, "seed": seed}
            one = folder / f"{steps}-{place}-{seed}"
            one.mkdir(parents=True)
            (one / "run.json").write_text(
                json.dumps(run | {"score": score, "config": config})
            )


def trial(tool, folder, monkeypatch, capsys, score, edit=None, attempt=1, studied=True):
    for steps, old in zip(CHECKS, (40, 50, 90), strict=True):
        write(folder / "old", steps, old)
    write(folder / "new", 1000, score, edit, studied=studied)
    argv = ["trial", "--camera", "rgb", "--steps", "1000", "--attempt", str(attempt)]
    argv += ["--before", str(folder / "old"), "--after", str(folder / "new")]
    monkeypatch.setattr("sys.argv", argv)
    tool.main()
    return capsys.readouterr().out.splitlines()[-1]


@pytest.mark.parametrize(
    ("score", "attempt", "end"),
    [
        (50.5, 1, "+0.50 per 100: go on"),
        (50, 1, "make the one change"),
        (45, 1, "make the one change"),
        (45, 2, "no gain at known places"),
    ],
)
def test_it_is_held_against_milestone_3s_model_of_the_same_length(
    tool, tmp_path, monkeypatch, capsys, score, attempt, end
):
    assert end in trial(tool, tmp_path, monkeypatch, capsys, score, attempt=attempt)


def one(place, draw, change):
    def edit(config, at, seed):
        if (at, seed) == (place, draw):
            change(config)

    return edit


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda c, *_: c["recipe"].update(batch_size=4), r"not \['batch_size'\]"),
        (lambda c, *_: c.update(weights="x"), r"not \['weights'\]"),
        (lambda c, *_: c.update(tiling={}), r"not \['tiling'\]"),
        (one("Baker", 8, lambda c: c.pop("studied")), "the weights it should"),
        (one("Baker", 8, lambda c: c["studied"].update(seed=7)), "planned study"),
        (lambda c, *_: c["studied"].update(camera="thermal"), "planned study"),
        (lambda c, *_: c["studied"].update(batch=8), "planned study"),
        (lambda c, *_: c["studied"]["settings"].update(steps=20), "planned study"),
        (lambda c, *_: c["studied"].update(commit="s-dirty"), "not on main"),
        (lambda c, *_: c["recipe"].update(learning_rate=1), r"not \['learning_rate'\]"),
        (
            one("Carnation", 8, lambda c: c["studied"].update(weights_sha256="z")),
            "another study run",
        ),
        (lambda c, *_: c["studied"].update(weights_sha256="z"), "share a study run"),
        (
            lambda c, _, seed: c["studied"].update(commit=str(seed)),
            "different code",
        ),
    ],
)
def test_only_the_study_may_differ(tool, tmp_path, monkeypatch, capsys, edit, message):
    with pytest.raises(SystemExit, match=message):
        trial(tool, tmp_path, monkeypatch, capsys, 60, edit)


def test_trials_that_never_studied_are_refused(tool, tmp_path, monkeypatch, capsys):
    with pytest.raises(SystemExit, match="the weights it should"):
        trial(tool, tmp_path, monkeypatch, capsys, 60, studied=False)


def test_studied_trials_are_not_milestone_3s(tool, tmp_path):
    write(tmp_path, 1000, 60, studied=True)
    with pytest.raises(SystemExit, match="the weights it should"):
        tool.read(tmp_path, "rgb", tmp_path, dinov2=True)


def test_a_different_number_of_readers_is_no_difference(
    tool, tmp_path, monkeypatch, capsys
):
    def edit(config, *_):
        config["recipe"]["workers"] = 0

    assert "go on" in trial(tool, tmp_path, monkeypatch, capsys, 60, edit)
