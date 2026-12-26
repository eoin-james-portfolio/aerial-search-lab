"""The plan's definition of a win, applied to two detectors (#442)."""

import importlib.util
import json
from pathlib import Path

import pytest

TOOLS = Path(__file__).parents[3] / "tools"


@pytest.fixture
def tool(monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    path = TOOLS / "compare_detectors.py"
    spec = importlib.util.spec_from_file_location("compare", path)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "code_of", lambda commit: commit)
    return module


def score(hits: float) -> dict:
    return {
        "people": 1000,
        "found": hits,
        "found_iou50": hits / 2,
        "by_size": {"small": {"people": 1000, "found": hits}},
        "clips_nobody_found": [],
        "clips_with_people": 2,
        "false_alarms_per_picture": 1.0,
        "false_alarms_per_minute": 300.0,
    }


def side(tool, arch: str, gain: dict | None = None, draws=(0, 0, 0)) -> dict:
    """Of 1,000 people 400 are found, plus what each place and each draw gains."""
    runs = {}
    for place in tool.PLACES:
        for seed, extra in zip(tool.SEEDS, draws, strict=True):
            hits = score(400 + (gain or {}).get(place, 0) + extra)
            worse = score(100)  # the other levels must not decide
            levels = {"test_level": hits, "tuning_level": worse}
            tenth = {"test_level": worse, "tuning_level": worse}
            recipe = {"arch": arch, "steps": 300, "eval_every": 100}
            recipe |= {"tile_zoom": 1, "batch_size": 8, "val_frames": 60}
            scores = {"1.0": levels, "0.1": tenth}
            runs[place, seed] = {"scores": scores, "recipe": recipe, "commit": arch}
            runs[place, seed] |= {"weights": f"{arch} weights", "tiling": {"merge": 1}}
    return runs


ALL = {"MtErie": 50, "Carnation": 50, "FHL": 50, "Baker": 50}


@pytest.mark.parametrize(
    ("gain", "draws", "win", "failed"),
    [
        (ALL, (0, 0, 0), True, None),
        (ALL, (0, 0, -1), False, "at least 5 more"),
        ({**ALL, "FHL": -20, "Baker": 150}, (0, 0, 0), True, None),
        ({"MtErie": 150, "Carnation": 150, "FHL": 0}, (0, 0, 0), False, "better at 3"),
        (ALL, (60, 0, -50), False, "ahead in each"),
        (dict.fromkeys(ALL, -50), (0, 0, 0), False, "at least 5 more"),
    ],
)
def test_a_win_needs_all_three(tool, gain, draws, win, failed):
    text = tool.report(side(tool, "small"), side(tool, "dino", gain, draws))
    assert text.endswith(f"dino over small: {'A win' if win else 'No win shown'}")
    missed = [line for line in text.splitlines() if line.startswith("- NOT met")]
    assert bool(missed) != win
    if failed:
        assert failed in missed[0]
        assert len(missed) == 1 or gain["MtErie"] < 0


def test_both_detectors_are_shown_in_order(tool):
    text = tool.report(side(tool, "small"), side(tool, "dino", ALL))
    assert "| before | small | 40.0 (40.0 to 40.0) |" in text
    assert "| after | dino | 45.0 (45.0 to 45.0) |" in text


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda runs: runs.pop(("FHL", 8)), "after: missing"),
        (lambda runs: runs["FHL", 8].update(commit="x"), "after: runs were made with"),
        (lambda runs: runs["FHL", 8]["recipe"].update(steps=1), "different settings"),
        (lambda runs: runs["FHL", 8].update(weights="x"), "different settings"),
        (
            lambda runs: [r["recipe"].update(eval_every=1) for r in runs.values()],
            "tuning checks",
        ),
        *(
            (
                lambda runs, k=k: [r["recipe"].update({k: 99}) for r in runs.values()],
                rf"did not see the same: \['{k}'\]",
            )
            for k in ("tile_zoom", "batch_size", "val_frames")
        ),
        (
            lambda runs: [r.update(tiling={"merge": 2}) for r in runs.values()],
            r"did not see the same: \['tiling'\]",
        ),
    ],
)
def test_an_unfair_comparison_is_refused(tool, change, message):
    after = side(tool, "dino", ALL)
    change(after)
    with pytest.raises(SystemExit, match=message):
        tool.report(side(tool, "small"), after)


def test_other_cameras_and_every_label_runs_are_left_out(tool, tmp_path, monkeypatch):
    kinds = [("rgb", "few"), ("rgb", "every"), ("thermal", "few")]
    for camera, labels in kinds:
        folder = tmp_path / f"{camera}-{labels}"
        folder.mkdir()
        config = {"config": {"camera": camera, "labels": labels}}
        (folder / "run.json").write_text(json.dumps(config))
    seen = []
    key = ("rgb", "few", "FHL", 7)
    monkeypatch.setattr(tool, "load", lambda d, _: (key, seen.append(d.name) or {}))
    assert list(tool.read(tmp_path, "rgb", tmp_path)) == [("FHL", 7)]
    assert seen == ["rgb-few"]


def test_an_exact_tie_is_not_better(tool):
    """The same total in another order differs by rounding when it is averaged."""
    before, after = side(tool, "small"), side(tool, "dino", ALL)
    for place in ("MtErie", "Carnation"):
        for runs, hits in ((before, (400, 400, 420)), (after, (396, 397, 427))):
            for seed, one in zip(tool.SEEDS, hits, strict=True):
                runs[place, seed]["scores"]["1.0"]["test_level"] = score(one)
    text = tool.verdict(before, after)
    assert "NOT met: better at 3 of 4 places: 2 (" in text


def test_places_are_judged_at_overlap_a_quarter(tool):
    before, after = side(tool, "small"), side(tool, "dino", ALL)
    for run in after.values():
        run["scores"]["1.0"]["test_level"]["found_iou50"] = 0
    assert tool.verdict(before, after).endswith("A win")


def write_runs(folder: Path, runs: dict) -> None:
    for (place, seed), run in runs.items():
        one = folder / f"{place}-{seed}"
        one.mkdir(parents=True)
        config = {"camera": "rgb", "labels": "few"}
        (one / "run.json").write_text(json.dumps({"config": config, "run": run}))


@pytest.fixture
def saved(tool, tmp_path, monkeypatch):
    def load(folder, _):
        place, seed = folder.name.split("-")
        run = json.loads((folder / "run.json").read_text())["run"]
        return ("rgb", "few", place, int(seed)), run

    monkeypatch.setattr(tool, "load", load)
    write_runs(tmp_path / "old", side(tool, "small"))
    write_runs(tmp_path / "new", side(tool, "dino", ALL))
    return tmp_path


def test_the_command_keeps_before_and_after_apart(tool, saved, monkeypatch, capsys):
    folders = ["--before", str(saved / "old"), "--after", str(saved / "new")]
    monkeypatch.setattr("sys.argv", ["compare", "--camera", "rgb", *folders])
    tool.main()
    text = capsys.readouterr().out
    assert text.startswith("Camera: rgb")
    assert "- weights: small weights before, dino weights after" in text
    assert "- commits after: dino" in text
    assert text.endswith("dino over small: A win\n")


def test_a_repeated_run_is_refused(tool, saved):
    write_runs(saved / "old" / "again", side(tool, "small"))
    with pytest.raises(SystemExit, match="repeats"):
        tool.read(saved / "old", "rgb", saved)


def studied(tool, gain=ALL) -> dict:
    """The runs of `side`, each draw started from its own study run."""
    runs = side(tool, "dino", gain)
    for (_, seed), run in runs.items():
        run["studied"] = {"seed": seed, "weights_sha256": f"w{seed}", "commit": "s"}
    return runs


def test_a_studied_detector_is_compared_with_the_same_one_unstudied(tool):
    text = tool.report(side(tool, "dino"), studied(tool), only_study=True)
    assert text.endswith("dino, studied over dino: A win")
    # And with the small detector, where more may differ.
    text = tool.report(side(tool, "small"), studied(tool))
    assert text.endswith("dino, studied over small: A win")


@pytest.mark.parametrize("name", ["steps", "learning_rate", "arch", "weights"])
def test_nothing_but_the_study_may_differ(tool, name):
    after = studied(tool)
    for run in after.values():
        if name == "steps":
            run["recipe"].update(steps=1000, eval_every=200)
        elif name == "weights":
            run["weights"] = "another DINOv2"
        else:
            run["recipe"][name] = "x"
    with pytest.raises(SystemExit, match=f"only the study may differ.*{name}"):
        tool.report(side(tool, "dino"), after, only_study=True)


def test_runs_that_forgot_the_study_are_refused(tool):
    with pytest.raises(SystemExit, match="only the study may differ"):
        tool.report(side(tool, "dino"), side(tool, "dino", ALL), only_study=True)
    with pytest.raises(SystemExit, match="only the study may differ"):
        tool.report(studied(tool), studied(tool), only_study=True)
    after = studied(tool)
    after["FHL", 8]["studied"] = None
    with pytest.raises(SystemExit, match="different settings"):
        tool.report(side(tool, "dino"), after, only_study=True)


@pytest.mark.parametrize(
    "change",
    [
        lambda s: s.update(seed=7),  # draw 8 from study 7
        lambda s: s.update(weights_sha256="w9"),  # one place from another study
    ],
)
def test_each_draw_has_its_own_study_run(tool, change):
    after = studied(tool)
    change(after["FHL", 8]["studied"])
    with pytest.raises(SystemExit, match="its own study run"):
        tool.report(side(tool, "dino"), after, only_study=True)
    same = studied(tool)
    for run in same.values():
        run["studied"]["weights_sha256"] = "one"
    with pytest.raises(SystemExit, match="its own study run"):
        tool.report(side(tool, "dino"), same, only_study=True)


def test_two_dinov2_detectors_are_held_to_the_study_without_the_flag(tool):
    after = studied(tool)
    for run in after.values():
        run["recipe"]["learning_rate"] = 1
    with pytest.raises(SystemExit, match="only the study may differ"):
        tool.report(side(tool, "dino"), after)


def test_studies_of_two_kinds_are_refused(tool):
    after = studied(tool)
    after["FHL", 8]["studied"]["commit"] = "other"
    with pytest.raises(SystemExit, match="different settings"):
        tool.report(side(tool, "dino"), after)


def test_the_command_passes_the_flag_on(tool, monkeypatch):
    monkeypatch.setattr(tool, "read", lambda folder, *_: side(tool, "dino"))
    argv = ["compare", "--camera", "rgb", "--before", "a", "--after", "b"]
    monkeypatch.setattr("sys.argv", argv)
    tool.main()
    monkeypatch.setattr("sys.argv", [*argv, "--only-study-differs"])
    with pytest.raises(SystemExit, match="only the study may differ"):
        tool.main()
