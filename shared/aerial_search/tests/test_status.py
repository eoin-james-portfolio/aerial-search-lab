"""The status page's data must agree with the plan; a stale page misleads."""

import json
import re
from datetime import date

from aerial_search import REPO_ROOT

STATUS = json.loads((REPO_ROOT / "status/status.json").read_text())


def test_the_status_file_matches_the_milestone_table():
    rows = re.findall(
        r"^\| (\d\d) \|.*\| \**(\w+)\** \|$",
        (REPO_ROOT / "project.md").read_text(),
        re.M,
    )
    page = [
        (m["id"], m["status"])
        for m in STATUS["milestones"]
        if m["status"] != "proposed"
    ]
    assert page == rows


def test_the_live_milestone_has_a_file_with_the_same_end_date():
    live = [m for m in STATUS["milestones"] if m["status"] == "live"]
    assert len(live) <= 1
    for milestone in live:
        (path,) = (REPO_ROOT / "milestones").glob(f"{milestone['id']}-*.md")
        assert f"## End date\n\n{milestone['end']}" in path.read_text()


def test_dates_are_valid_and_in_order():
    for milestone in STATUS["milestones"]:
        start, end = (date.fromisoformat(milestone[k]) for k in ("start", "end"))
        assert start <= end
    updates = [date.fromisoformat(u["date"]) for u in STATUS["updates"]]
    assert updates == sorted(updates, reverse=True)
