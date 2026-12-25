import logging
import os
from argparse import ArgumentParser

from bencherscaffold.dual_stack_service import (
    DualStackGRCPService,
    add_listen_argument,
    resolve_listen_entries,
)
from bencherscaffold.protoclasses.bencher_pb2 import (
    BenchmarkRequest,
    ConstraintValue,
    EvaluationResult,
    ObjectiveValue,
)

from constellarationbenchmark.worker import Worker

LISTEN_HOST_ENV_VAR = "BENCHER_CONSTELLARATION_HOST"

# Mirrors benchmark-registry.json. The constraints are normalised violations, and
# ConStellaration counts a design as feasible up to a violation of 0.01.
BENCHMARKS = {
    "constellaration-geometrical": {
        "dimensions": 80,
        "type": "purely_continuous",
        "objectives": [{"name": "f0"}],
        "constraints": [
            {"name": "aspect_ratio", "type": "inequality", "upper": 0.01},
            {"name": "average_triangularity", "type": "inequality", "upper": 0.01},
            {"name": "edge_rotational_transform", "type": "inequality", "upper": 0.01},
        ],
    },
}

# Returned when VMEC++ fails or exceeds the time limit. Finite, because agents cannot
# fit NaN, clearly infeasible, and close to the range of real values, because extreme
# penalties distort the agents' models.
FAILED_OBJECTIVE = 6.0
FAILED_VIOLATION = 0.5


class ConstellarationServiceServicer(DualStackGRCPService):
    def __init__(self, port: int = 50062, listen_hosts=None, worker=None):
        super().__init__(port=port, n_cores=1, listen_hosts=listen_hosts)
        timeout = float(os.environ.get("CONSTELLARATION_TIMEOUT", 60))
        self.worker = worker or Worker(timeout)

    def evaluate_point(self, request: BenchmarkRequest, context) -> EvaluationResult:
        x = [v.value for v in request.point.values]
        return self.evaluate(request.benchmark.name, x)

    def evaluate(self, name: str, x, seed: int | None = None) -> EvaluationResult:
        """Evaluate a point in [0, 1]^d. Deterministic, so `seed` is unused."""
        if name not in BENCHMARKS:
            raise ValueError(f"Invalid benchmark name {name!r}")
        spec = BENCHMARKS[name]
        if len(x) != spec["dimensions"]:
            raise ValueError(f"Expected {spec['dimensions']} values, got {len(x)}")
        names = [c["name"] for c in spec["constraints"]]
        result = self.worker.evaluate([float(v) for v in x])
        if result is None:
            result = FAILED_OBJECTIVE, [FAILED_VIOLATION] * len(names)
        objective, violations = result
        return EvaluationResult(
            objectives=[ObjectiveValue(name="f0", value=objective)],
            constraints=[
                ConstraintValue(name=n, value=v)
                for n, v in zip(names, violations, strict=True)
            ],
        )


def serve():
    parser = ArgumentParser()
    parser.add_argument(
        "-p", "--port",
        type=int,
        default=int(os.environ.get("BENCHER_CONSTELLARATION_PORT", 50062)),
        help="The port number to start the server on. Default is 50062. "
             "Can also be set via the BENCHER_CONSTELLARATION_PORT environment variable.",
    )
    add_listen_argument(parser, env_var=LISTEN_HOST_ENV_VAR)
    args = parser.parse_args()

    logging.basicConfig()
    ConstellarationServiceServicer(
        port=args.port,
        listen_hosts=resolve_listen_entries(args.listen_hosts, env_var=LISTEN_HOST_ENV_VAR),
    ).serve()


if __name__ == "__main__":
    serve()
