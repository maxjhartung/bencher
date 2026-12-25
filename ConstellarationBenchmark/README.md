# ConstellarationBenchmark

Serves `constellaration-geometrical`, the geometrical problem of the
[ConStellaration benchmark](https://github.com/proximafusion/constellaration) (v0.2.6).

- Input: 80 values in [0, 1], mapped to the Fourier coefficients (m, n <= 4) of the
  plasma boundary, in a box around the shape in `centre.json`. The centre satisfies the
  aspect ratio and triangularity constraints but not the rotational transform one.
- Objective `f0`: maximum elongation (minimise).
- Constraints `aspect_ratio`, `average_triangularity`, `edge_rotational_transform`:
  normalised violations. Like the benchmark, a value <= 0.01 counts as feasible.
- Fidelity: `low_fidelity` VMEC++, a few seconds per point. Score final designs with
  `problem.official_evaluation(x)`, which runs the leaderboard's high-fidelity
  evaluation and takes a minute or more.
- Equilibria that fail or exceed the time limit return the penalty values in `main.py`.

Installing it compiles `booz-xform`, which needs `cmake` and `libnetcdf-dev`.

| Variable | Default | Meaning |
|---|---|---|
| `BENCHER_CONSTELLARATION_PORT` | 50062 | Service port |
| `BENCHER_CONSTELLARATION_HOST` | `0.0.0.0,[::]` | Listen address |
| `CONSTELLARATION_TIMEOUT` | 60 | Seconds allowed per evaluation |
