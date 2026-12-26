"""DINOv2's trial: its plan, the length it picks, its stop line, its refusals (#442)."""

import argparse
import importlib.util
import json
import shlex
from pathlib import Path

import pytest
from finetuned_detector import cli

TOOLS = Path(__file__).parents[3] / "tools"
DINO = "fasterrcnn_dinov2_small"
HARDEST = {"rgb": "Carnation", "thermal": "FHL"}
CHECKS = {300: 100, 1000: 200, 3000: 500}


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
    monkeypatch.setitem(module.settings.__globals__, "code_of", lambda commit: commit)
    return module


def write(folder: Path, arch: str, steps: int, score: float, /, **change) -> None:
    """The runs of one length; `change` edits a run, its config or its recipe."""
    camera = change.pop("camera", "rgb")
    for place in (HARDEST[camera], "Baker"):
        for seed in (7, 8, 9):
            recipe: dict = {"arch": arch, "steps": steps, "eval_every": CHECKS[steps]}
            recipe |= {"batch_size": 8, "learning_rate": 0.1}
            config: dict = {"camera": camera, "labels": "few", "tiling": {"overlap": 1}}
            config |= {"weights": "w", "studied": None}
            run: dict = {"status": "completed", "dirty": "", "commit_on_main": True}
            run |= {"scratch": arch == DINO, "commit": arch, "fold": place}
            run |= {"seed": seed, "score": score}
            for part in (recipe, config, run):
                part |= {k: v for k, v in change.items() if k in part}
            one = folder / f"{steps}-{place}-{seed}"
            one.mkdir(parents=True)
            text = json.dumps(run | {"config": config | {"recipe": recipe}})
            (one / "run.json").write_text(text)


def run_tool(tool, folder, monkeypatch, capsys, scores, *, attempt=1, **change) -> str:
    camera = change.get("camera", "rgb")
    write(folder / "old", "small", 300, 50, camera=camera)
    for steps, score in zip(CHECKS, scores, strict=True):
        write(folder / "new", DINO, steps, score, **change)
    argv = ["trial", "--camera", camera, "--attempt", str(attempt)]
    argv += ["--before", str(folder / "old"), "--after", str(folder / "new")]
    monkeypatch.setattr("sys.argv", argv)
    tool.main()
    return capsys.readouterr().out


@pytest.mark.parametrize("camera", ["rgb", "thermal"])
@pytest.mark.parametrize(
    ("scores", "attempt", "end"),
    [
        ((52, 56, 56.5), 1, "1000 steps chosen, +6.00 per 100: go on"),
        ((50.5, 50, 49), 1, "300 steps chosen, +0.50 per 100: go on"),
        ((49.5, 50.2, 49), 1, "1000 steps chosen, +0.20 per 100: go on"),
        ((40, 45, 50), 1, "make the one change and try again"),
        ((40, 45, 50), 2, "stop line met"),
    ],
)
def test_it_stops_only_when_no_length_finds_more(
    tool, tmp_path, monkeypatch, capsys, camera, scores, attempt, end
):
    given = {"attempt": attempt, "camera": camera}
    text = run_tool(tool, tmp_path, monkeypatch, capsys, scores, **given)
    assert end in text.splitlines()[-1]
    assert f"{HARDEST[camera]}, draw 9" in text


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"batch_size": 2}, r"did not see the same: \['batch_size'\]"),
        ({"tiling": {"overlap": 2}}, r"did not see the same: \['tiling'\]"),
        ({"eval_every": 10}, "tuning checks"),
        ({"dirty": " M x"}, "not a clean"),
        ({"commit_on_main": False}, "not a clean"),
        ({"arch": "small"}, "other detector"),
    ],
)
def test_an_unfair_trial_is_refused(
    tool, tmp_path, monkeypatch, capsys, change, message
):
    with pytest.raises(SystemExit, match=message):
        run_tool(tool, tmp_path, monkeypatch, capsys, (60, 60, 60), **change)


@pytest.mark.parametrize("change", [{"commit": "b"}, {"learning_rate": 1.0}])
def test_mixed_missing_or_repeated_trials_are_refused(tool, tmp_path, change):
    def read(dinov2=True):
        return tool.read(tmp_path, "rgb", tmp_path, dinov2=dinov2)

    write(tmp_path, DINO, 300, 50)
    with pytest.raises(SystemExit, match="missing"):
        read()
    write(tmp_path / "again", DINO, 300, 50)
    with pytest.raises(SystemExit, match="repeats"):
        read()
    write(tmp_path / "Z", DINO, 1000, 50, **change)
    with pytest.raises(SystemExit, match="other settings"):
        tool.read(tmp_path / "Z" / "..", "rgb", tmp_path, dinov2=True)


def test_the_plan_trains_dinov2_as_the_log_says():
    text = (TOOLS / "kaggle_job.py").read_text()
    plans: dict = {}
    start, end = text.index("TILED = "), text.index('PLAN = JOB["plan"]')
    exec(text[start:end], plans)  # the rest of the file starts the job
    parser = argparse.ArgumentParser()
    cli.add_baseline_flags(parser, cloud=False)
    for steps, every in CHECKS.items():
        plan = plans["PLANS"][f"few-labels-dinov2-{steps}"]
        for camera, zoom in (("rgb", 1), ("thermal", 2)):
            (flags,) = plan[camera].values()
            args = parser.parse_args([camera, "--fold", "Baker", *shlex.split(flags)])
            assert (args.arch, args.labels, args.optimiser) == (DINO, "few", "adamw")
            assert (args.learning_rate, args.backbone_learning_rate) == (1e-4, 1e-5)
            assert (args.steps, args.eval_every) == (steps, every)
            assert (args.input, args.tile_zoom, args.scratch) == ("tiled", zoom, True)
            (flags,) = plans["PLANS"][f"few-labels-studied-{steps}"][camera].values()
            flags = flags.format(camera=camera, seed=8, study="abc1234")
            given = [camera, "--fold", "Baker", *shlex.split(flags)]
            studied = parser.parse_args(given)
            assert studied.studied == Path(f"/results/study-{camera}-s8-abc1234")
            studied.studied = None
            assert studied == args  # nothing but the study differs
