"""The project page's data must agree with the plan; a stale page misleads."""

import json
import re

from aerial_search import REPO_ROOT

PAGE = json.loads((REPO_ROOT / "status/project-page.json").read_text())
PLANNED = {"proposed", "approved"}


def test_the_page_matches_the_milestone_table():
    rows = re.findall(
        r"^\| \d\d \| ([^|]+) \|.*\| (\w+) \|$",
        (REPO_ROOT / "project.md").read_text(),
        re.M,
    )
    plan = [(name, "planned" if s in PLANNED else s) for name, s in rows]
    assert [(m["name"], m["state"]) for m in PAGE["milestones"]] == plan


def test_the_live_milestone_has_a_file_with_the_same_end_date():
    live = [(n, m) for n, m in enumerate(PAGE["milestones"], 1) if m["state"] == "live"]
    assert len(live) <= 1
    for number, milestone in live:
        (path,) = (REPO_ROOT / "milestones").glob(f"{number:02}-*.md")
        assert f"## End date\n\n{milestone['end']}" in path.read_text()


def test_the_page_is_as_new_as_the_newest_log_entry():
    logged = [
        day
        for path in (REPO_ROOT / "milestones").glob("*.md")
        for day in re.findall(r"^- (\d{4}-\d\d-\d\d) ·", path.read_text(), re.M)
    ]
    assert logged
    assert PAGE["updated"] >= max(logged), "a milestone Log is newer than the page"
