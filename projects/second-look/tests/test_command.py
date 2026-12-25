"""The command hands each option to the run it starts."""

from pathlib import Path

import pytest
import torch
from second_look import cli, experiment
from second_look.recipe import Recipe

COMMAND = ["second-look", "lora", "--detector-run", "outputs/d", "--seed", "8"]


def test_the_command_runs_the_arm_it_names_with_the_fixed_settings(monkeypatch, capsys):
    calls: list[dict] = []
    monkeypatch.setattr(
        experiment, "run_second_look", lambda **given: calls.append(given) or {"n": 1}
    )
    cli.main([*COMMAND, "--device", "cuda", "--run-name", "m/x"])
    cli.main([*COMMAND, "--steps", "5", "--scratch"])
    normal, short = calls
    assert normal["arm"] == "lora"
    assert normal["detector_run"] == Path("outputs/d")
    assert normal["seed"] == 8
    assert normal["device"] == torch.device("cuda")
    assert normal["run_name"] == "m/x"
    assert normal["recipe"] == Recipe()
    assert not normal["scratch"]
    assert short["recipe"].steps == 5
    assert short["scratch"]
    assert '"n": 1' in capsys.readouterr().out


def test_a_refused_run_stops_with_its_reason(monkeypatch):
    def refuse(**_: object) -> None:
        raise ValueError("another commit")

    monkeypatch.setattr(experiment, "run_second_look", refuse)
    with pytest.raises(SystemExit, match="another commit"):
        cli.main(COMMAND)
