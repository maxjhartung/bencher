"""A worker process with a time limit, since a VMEC++ solve cannot be interrupted."""
import math
import multiprocessing
import os
import threading


def _serve(connection):
    os.environ["JAX_PLATFORMS"] = "cpu"
    from constellarationbenchmark import problem

    connection.send("ready")
    while True:
        try:
            x = connection.recv()
        except EOFError:  # the service has shut down
            return
        try:
            connection.send(problem.evaluate(x))
        except Exception as error:  # VMEC++ raises if the equilibrium does not converge
            print(f"evaluation failed: {type(error).__name__}: {error}", flush=True)
            connection.send(None)


class Worker:
    def __init__(self, timeout: float):
        self._timeout = timeout
        self._lock = threading.Lock()
        self._start()

    def _start(self):
        context = multiprocessing.get_context("spawn")
        self._connection, theirs = context.Pipe()
        self._process = context.Process(target=_serve, args=(theirs,), daemon=True)
        self._process.start()
        theirs.close()
        self._connection.recv()

    def evaluate(self, x) -> tuple[float, list[float]] | None:
        """Result of problem.evaluate, or None if it failed or took too long."""
        with self._lock:
            try:
                self._connection.send(x)
                if self._connection.poll(self._timeout):
                    result = self._connection.recv()
                    if result and all(map(math.isfinite, [result[0], *result[1]])):
                        return result
                    return None
                print(f"evaluation exceeded {self._timeout} s", flush=True)
            except (EOFError, ConnectionError):
                print("worker died during an evaluation", flush=True)
            self._process.kill()
            self._process.join()
            self._start()
            return None
