"""Evaluates the centre of the search box and checks how failures are reported."""
import numpy as np
import pytest

from constellarationbenchmark.main import (
    BENCHMARKS,
    FAILED_OBJECTIVE,
    FAILED_VIOLATION,
    ConstellarationServiceServicer,
)
from constellarationbenchmark.worker import Worker

NAME = "constellaration-geometrical"
CONSTRAINTS = [c["name"] for c in BENCHMARKS[NAME]["constraints"]]


class _FailingWorker:
    def evaluate(self, x):
        return None


@pytest.fixture(scope="module")
def servicer():
    return ConstellarationServiceServicer()


def test_the_centre_violates_only_the_rotational_transform(servicer):
    result = servicer.evaluate(NAME, [0.5] * 80)
    values = {c.name: c.value for c in result.constraints}
    assert list(values) == CONSTRAINTS
    assert values["aspect_ratio"] <= 0.01
    assert values["average_triangularity"] <= 0.01
    assert values["edge_rotational_transform"] == pytest.approx(0.163, abs=0.01)
    assert result.objectives[0].value == pytest.approx(3.72, abs=0.02)


def test_a_failed_equilibrium_returns_the_penalties():
    result = ConstellarationServiceServicer(worker=_FailingWorker()).evaluate(
        NAME, [0.5] * 80
    )
    assert result.objectives[0].value == FAILED_OBJECTIVE
    assert [c.value for c in result.constraints] == [FAILED_VIOLATION] * 3


def test_the_worker_recovers_after_a_timeout():
    worker = Worker(timeout=0.01)
    assert worker.evaluate([0.5] * 80) is None
    worker._timeout = 60
    objective, violations = worker.evaluate([0.5] * 80)
    assert np.isfinite([objective, *violations]).all()


def test_wrong_dimension_is_rejected(servicer):
    with pytest.raises(ValueError, match="Expected 80 values"):
        servicer.evaluate(NAME, [0.5] * 79)
