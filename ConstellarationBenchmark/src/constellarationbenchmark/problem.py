"""The geometrical ConStellaration problem as a function on [0, 1]^80."""
import functools
from importlib import resources

import jax.numpy as jnp
import numpy as np
from constellaration import forward_model, problems
from constellaration.geometry import surface_rz_fourier as rz_fourier
from constellaration.mhd import vmec_settings
from constellaration.utils import pytree

pytree.register_pydantic_data(
    rz_fourier.SurfaceRZFourier,
    meta_fields=["n_field_periods", "is_stellarator_symmetric"],
)

# Modes and spectral scaling of ConStellaration's own baseline
# (optimization_examples/launch_alm_geometric_problem.py).
MAX_MODE = 4
SPECTRUM_SCALING = 1.5
# Half width of the search box around centre.json, in scaled coefficients.
HALF_WIDTH = 0.15

SEARCH_SETTINGS = forward_model.ConstellarationSettings(
    vmec_preset_settings=vmec_settings.VmecPresetSettings(fidelity="low_fidelity"),
    boozer_preset_settings=None,
    qi_settings=None,
    turbulent_settings=None,
)
PROBLEM = problems.GeometricalProblem()


@functools.lru_cache(maxsize=1)
def _parametrization():
    """Free coefficients of the centre, their scales, and the way back to a boundary."""
    text = (resources.files("constellarationbenchmark") / "centre.json").read_text()
    centre = rz_fourier.SurfaceRZFourier.model_validate_json(text)
    mask = rz_fourier.build_mask(
        centre, max_poloidal_mode=MAX_MODE, max_toroidal_mode=MAX_MODE
    )
    coefficients, unravel = pytree.mask_and_ravel(pytree=centre, mask=mask)
    scale = rz_fourier.compute_infinity_norm_spectrum_scaling_fun(
        centre.poloidal_modes.flatten(),
        centre.toroidal_modes.flatten(),
        SPECTRUM_SCALING,
    ).reshape(centre.poloidal_modes.shape)
    scale = np.concatenate(
        [scale[np.asarray(mask.r_cos)], scale[np.asarray(mask.z_sin)]]
    )
    return np.asarray(coefficients), scale, unravel


def to_boundary(x) -> rz_fourier.SurfaceRZFourier:
    """The plasma boundary for a point in [0, 1]^80; 0.5 everywhere is the centre."""
    centre, scale, unravel = _parametrization()
    return unravel(jnp.asarray(centre + HALF_WIDTH * (2 * np.asarray(x) - 1) * scale))


def evaluate(x) -> tuple[float, list[float]]:
    """Maximum elongation and the three normalised constraint violations."""
    metrics, _ = forward_model.forward_model(to_boundary(x), settings=SEARCH_SETTINGS)
    violations = PROBLEM._normalized_constraint_violations(metrics)
    return float(metrics.max_elongation), [float(v) for v in violations]


def official_evaluation(x) -> problems.EvaluationSingleObjective:
    """Score as on the leaderboard: high fidelity, takes a minute or more."""
    return PROBLEM.evaluate(to_boundary(x))
