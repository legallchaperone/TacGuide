"""flops.py: the reported numbers are pinned, so a change to the counting shows up here."""

import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from tacguide import flops


def total(spec):
    return flops.parse_run(spec).summary()


@pytest.mark.parametrize(
    ("spec", "model", "hardware"),
    [
        ("gc_A", 1.469e19, 1.959e19),
        ("gc_B", 1.795e19, 2.393e19),
        ("gc_OPSD_frozen", 6.339e18, 7.563e18),
    ],
)
def test_pinned_totals(spec, model, hardware):
    row = total(spec)
    assert row["total_model"] == pytest.approx(model, rel=1e-3)
    assert row["total_hardware"] == pytest.approx(hardware, rel=1e-3)


def test_parameter_counts_match_checkpoints():
    # Per-token linear parameters read from the gc_A checkpoint header (flops.py --verify).
    assert flops.LM_PARAMS == 1_981_808_640
    assert flops.EXPERT_PARAMS == 311_427_072
    assert flops.SIGLIP_PARAMS == 411_070_464
    assert flops.ANYTOUCH_PARAMS == 84_934_656


def test_prefix_tokens():
    assert flops.prefix_tokens("A") == 2 * 256 + 2 * 36 + 200
    assert flops.prefix_tokens("B") == 3 * 256 + 200


def test_names_and_steps():
    assert flops.parse_run("gc_OPSD_frozen").kind == "OPSD"
    assert flops.parse_run("gc_D_w1.5=100").kind == "D"
    assert flops.parse_run("gc_C=10").steps == 10
    with pytest.raises(SystemExit):
        flops.parse_run("gc_C")  # steps unknown


def test_distillation_costs_more_than_its_student():
    assert total("gc_C=1")["per_step_model"] > total("gc_B=1")["per_step_model"]
    assert total("gc_D_w2=1")["per_step_model"] > total("gc_C=1")["per_step_model"]
