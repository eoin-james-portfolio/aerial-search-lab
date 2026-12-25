"""The go-or-stop rule of milestone 06's trial."""

import numpy as np
import pytest
from second_look import rule

GOOD = {
    "recall_at_0.1": [[0.05] * 3, [0.05] * 3],
    "recall_at_1": [[-0.02] * 3, [-0.02] * 3],
    "recall_under_32px": [[0.0] * 3, [0.0] * 3],
    "recall_at_0.1_without_objects": [[0.02] * 3, [0.02] * 3],
}


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({}, "go"),  # every line itself passes
        ({"recall_at_0.1": [[0.0499] * 3, [0.0499] * 3]}, "unclear"),
        ({"recall_at_0.1": [[0.02] * 3, [0.02] * 3]}, "unclear"),
        ({"recall_at_0.1": [[0.0199] * 3, [0.0199] * 3]}, "stop"),
        ({"recall_at_0.1": [[0.2] * 3, [0.0] * 3]}, "unclear"),  # one fold gains
        ({"recall_at_0.1": [[0.2] * 3, [0.1, 0.1, -0.1]]}, "go"),  # a seed may lose
        ({"recall_at_1": [[-0.03] * 3, [-0.02] * 3]}, "unclear"),
        ({"recall_under_32px": [[-0.01] * 3, [0.0] * 3]}, "unclear"),
        ({"recall_at_0.1_without_objects": [[0.0] * 3, [0.03] * 3]}, "unclear"),
    ],
)
def test_the_rule_is_the_kill_section(change, expected):
    changes = {k: np.array(v) for k, v in {**GOOD, **change}.items()}
    assert rule.decide(changes) == expected


def test_two_seeds_give_no_verdict():
    with pytest.raises(ValueError, match="3 seeds"):
        rule.decide({k: np.array(v)[:, :2] for k, v in GOOD.items()})
