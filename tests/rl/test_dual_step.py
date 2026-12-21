import pytest

from sg_ev_rl.rl.train_service import dual_step


def test_plain_rule_unchanged():
    assert dual_step(0.0, 39.25, 0.05, 0.5, 20.0) == pytest.approx(19.6)  # first update of the old M3 run
    assert dual_step(19.6, 39.0, 0.05, 0.5, 20.0) == 20.0


def test_normalized_step_is_bounded_both_ways():
    assert dual_step(1.0, 39.25, 0.05, 0.25, 20.0, "normalized") == pytest.approx(1.25)  # huge violation
    assert dual_step(20.0, 0.0, 0.05, 0.25, 20.0, "normalized") == pytest.approx(19.75)  # no violation
    assert dual_step(5.0, 0.075, 0.05, 0.25, 20.0, "normalized") == pytest.approx(5.125)  # 50 % over budget
    assert dual_step(0.1, 0.0, 0.05, 0.25, 20.0, "normalized") == 0.0


def test_unknown_rule():
    from sg_ev_rl.rl.train_service import LagrangeCallback
    with pytest.raises(ValueError):
        LagrangeCallback({"unmet": 0.05}, {"unmet": 0.1}, 20.0, {"unmet": 0.0}, update="pid")
