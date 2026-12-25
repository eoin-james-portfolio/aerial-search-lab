"""Each initiative's doc must agree with its plan; a stale doc misleads."""

import json
import re
from pathlib import Path

import pytest
from aerial_search import REPO_ROOT

PLANS = sorted((REPO_ROOT / "initiatives").glob("*/initiative.md"))


def rows(plan: Path, section: str) -> list[dict[str, str]]:
    text = plan.read_text().split(f"\n## {section}\n")[1].split("\n## ")[0]
    lines = [line for line in text.splitlines() if line.startswith("|")]
    cells = [[c.strip() for c in line.strip("|").split("|")] for line in lines]
    return [dict(zip(cells[0], row, strict=True)) for row in cells[2:]]


@pytest.mark.parametrize("plan", PLANS, ids=lambda plan: plan.parent.name)
def test_the_doc_matches_the_plan(plan: Path):
    doc = json.loads((plan.parent / "doc.json").read_text())
    milestones, goals = rows(plan, "Milestones"), rows(plan, "Goals")
    assert [m["name"] for m in doc["milestones"]] == [m["Name"] for m in milestones]
    shown = [m["state"].replace("planned", "approved") for m in doc["milestones"]]
    assert shown == [m["Status"].replace("proposed", "approved") for m in milestones]
    assert shown.count("live") <= 1
    assert [(g["name"], g["target"]) for g in doc["goals"]] == [
        (g["Goal"], g["Target"]) for g in goals
    ]


@pytest.mark.parametrize("plan", PLANS, ids=lambda plan: plan.parent.name)
def test_the_doc_is_as_new_as_the_newest_log_entry(plan: Path):
    doc = json.loads((plan.parent / "doc.json").read_text())
    logged = [
        day
        for path in (REPO_ROOT / "milestones" / plan.parent.name).glob("*.md")
        for day in re.findall(r"^- (\d{4}-\d\d-\d\d) ·", path.read_text(), re.M)
    ]
    assert logged
    assert doc["updated"] >= max(logged), "a milestone Log is newer than doc.json"
