"""The second look's command, run through `aerial-search`."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from aerial_search import cli as shared

ARMS = ("frozen", "lora")


def build_parser() -> argparse.ArgumentParser:
    """The parser of this project's commands, as `aerial-search` runs them."""
    parser = argparse.ArgumentParser(prog="aerial-search")
    commands = parser.add_subparsers(dest="command", required=True)
    look = commands.add_parser(
        "second-look", help=shared.PROJECT_COMMANDS["second-look"].help
    )
    look.add_argument("arm", choices=ARMS)
    look.add_argument(
        "--detector-run",
        type=Path,
        required=True,
        help="a `train-baseline --box-labelled` run's directory; its camera, fold "
        "and label fraction are used",
    )
    look.add_argument("--seed", type=int, required=True, help="the detector run's")
    look.add_argument("--steps", type=int, help="scratch only: a shorter training")
    look.add_argument("--data-root", type=Path, default=Path("data/raw/wisard-full"))
    look.add_argument(
        "--manifests", type=Path, default=Path("data/manifests/wisard-full")
    )
    look.add_argument("--device", default="cpu", help="cpu or cuda for a normal run")
    look.add_argument("--workers", type=int, default=2)
    shared._add_run_flags(look)
    return parser


def main(argv: list[str]) -> None:
    """Run `second-look`; `argv` starts with its name."""
    args = build_parser().parse_args(argv)
    import torch
    from aerial_search import run

    from second_look.experiment import run_second_look
    from second_look.recipe import Recipe

    recipe = replace(Recipe(), steps=args.steps) if args.steps else Recipe()
    try:
        summary = run_second_look(
            arm=args.arm,
            detector_run=args.detector_run,
            manifests=args.manifests,
            data_root=args.data_root,
            seed=args.seed,
            recipe=recipe,
            scratch=args.scratch,
            run_name=args.run_name,
            device=torch.device(args.device),
            workers=args.workers,
        )
    except (run.ProvenanceError, ValueError) as error:
        raise SystemExit(f"second-look stopped: {error}") from error
    print(json.dumps(summary, indent=2))
