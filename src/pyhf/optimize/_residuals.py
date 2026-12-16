"""The likelihood of a HistFactory model as a sum of squared residuals."""

import numpy as np

from pyhf.tensor.manager import get_backend

# Main bins: below this fraction of the observed count, the residual continues
# linearly, so that it keeps growing for expected yields that become negative.
_MIN_YIELD_FRACTION = 1e-4


def supports_residuals(objective, pdf):
    """Whether the objective is the likelihood of a model that can be written as a sum of squares."""
    # avoid circular imports
    from pyhf.infer.mle import twice_nll
    from pyhf.pdf import Model

    return objective is twice_nll and isinstance(pdf, Model) and pdf.batch_size is None


def _poisson_residual(expected, observed):
    """
    Signed square root of the Poisson deviance, and its derivative with respect to ``expected``.
    """
    has_counts = observed > 0
    safe_observed = np.where(has_counts, observed, 1.0)
    expected = np.maximum(expected, 1e-300)
    shift = (expected - observed) / safe_observed
    # series for expected ~ observed, where the difference loses all precision
    series = shift**2 * (0.5 - shift / 3 + shift**2 / 4 - shift**3 / 5 + shift**4 / 6)
    half_deviance = np.where(
        np.abs(shift) < 1e-3,
        series,
        shift - np.log(np.where(has_counts, expected / safe_observed, 1.0)),
    )
    residual = np.where(
        has_counts,
        np.sign(shift) * np.sqrt(2 * safe_observed * np.maximum(half_deviance, 0.0)),
        np.sqrt(2 * expected),
    )
    near = np.abs(shift) < 1e-6
    derivative = np.where(
        has_counts & near,
        1 / np.sqrt(safe_observed),
        (1 - observed / expected) / np.where(residual == 0, 1.0, residual),
    )
    return residual, derivative


class Residuals:
    r"""
    Residuals :math:`r_i` with :math:`\sum_i r_i^2 = -2 \ln L + \mathrm{const.}`

    They are the deviance residuals of the Poisson terms and the pulls of the Gaussian terms.
    Parameters are the free parameters of the fit.
    """

    def __init__(self, data, pdf, pars, par_bounds, fixed_vals=None):
        tensorlib, _ = get_backend()
        self.pdf = pdf
        self.pars = np.array(tensorlib.tolist(tensorlib.astensor(pars)), dtype=float)
        bounds = np.asarray(par_bounds, dtype=float)
        is_free = bounds[:, 0] < bounds[:, 1]
        for index, value in fixed_vals or []:
            self.pars[index] = value
            is_free[index] = False
        self.free = np.flatnonzero(is_free)
        self.lower, self.upper = bounds[self.free].T
        self.x0 = np.clip(self.pars[self.free], self.lower, self.upper)

        self.observed = np.array(
            tensorlib.tolist(tensorlib.astensor(data)), dtype=float
        )
        n_main = pdf.config.nmaindata
        self.is_gaussian = np.zeros(len(self.observed), dtype=bool)
        self.sigma = np.ones(len(self.observed))
        gaussian = pdf.constraint_model.constraints_gaussian
        if gaussian.has_pdf():
            indices = n_main + np.asarray(gaussian._normal_data, dtype=int)
            self.is_gaussian[indices] = True
            self.sigma[indices] = np.asarray(gaussian._sigmas, dtype=float).reshape(-1)
        self.min_expected = _MIN_YIELD_FRACTION * self.observed
        self.min_expected[n_main:] = 0.0

    def all_pars(self, free_pars):
        """The parameters of the model for the given free parameters."""
        pars = self.pars.copy()
        pars[self.free] = free_pars
        return pars

    def _expected(self, free_pars):
        tensorlib, _ = get_backend()
        if tensorlib.name == "jax":
            from pyhf.optimize.opt_jax import expected_data

            return np.asarray(expected_data(self.pdf, self.all_pars(free_pars)))
        return np.asarray(
            self.pdf.expected_data(tensorlib.astensor(self.all_pars(free_pars))),
            dtype=float,
        )

    def _from_expected(self, expected):
        clipped = np.maximum(expected, self.min_expected)
        residual, derivative = _poisson_residual(
            clipped, np.where(self.is_gaussian, 1.0, self.observed)
        )
        residual = residual + (expected - clipped) * derivative * (
            self.min_expected > 0
        )
        return (
            np.where(
                self.is_gaussian, (expected - self.observed) / self.sigma, residual
            ),
            np.where(self.is_gaussian, 1 / self.sigma, derivative),
        )

    def __call__(self, free_pars):
        """The residuals."""
        return self._from_expected(self._expected(free_pars))[0]

    def jacobian(self, free_pars):
        """Derivatives of the residuals: exact for jax, and from finite differences otherwise."""
        tensorlib, _ = get_backend()
        free_pars = np.asarray(free_pars, dtype=float)
        if tensorlib.name == "jax":
            from pyhf.optimize.opt_jax import expected_data_jacobian

            jacobian = np.array(
                expected_data_jacobian(self.pdf, self.all_pars(free_pars))
            )[:, self.free]
            # e.g. normsys variations to zero, which are not differentiable everywhere
            columns = np.flatnonzero(~np.isfinite(jacobian).all(axis=0))
        else:
            jacobian = np.empty((len(self.observed), len(free_pars)))
            columns = range(len(free_pars))

        # The expected yields are smooth and of moderate size, unlike the
        # likelihood, so finite differences are accurate.
        for i in columns:
            step = 1e-6 * max(1.0, abs(free_pars[i]))
            high, low = free_pars.copy(), free_pars.copy()
            high[i] = min(free_pars[i] + step, self.upper[i])
            low[i] = max(free_pars[i] - step, self.lower[i])
            jacobian[:, i] = (self._expected(high) - self._expected(low)) / (
                high[i] - low[i]
            )
        derivative = self._from_expected(self._expected(free_pars))[1]
        return derivative[:, None] * jacobian

    def distance_to_minimum(self):
        """
        Estimate how far the objective is above its minimum within the bounds.

        This is the decrease of the sum of squares for linearized residuals.
        """
        from scipy.optimize import lsq_linear

        if not len(self.free):
            return 0.0
        residual, jacobian = self(self.x0), self.jacobian(self.x0)
        if not (np.isfinite(residual).all() and np.isfinite(jacobian).all()):
            return np.inf
        norm = np.sqrt((jacobian**2).sum(axis=0))
        used = norm > 1e-10 * max(norm.max(), 1e-300)
        if not used.any():
            return 0.0
        scaled = jacobian[:, used] / norm[used]
        step = lsq_linear(
            scaled,
            -residual,
            bounds=(
                (self.lower - self.x0)[used] * norm[used],
                (self.upper - self.x0)[used] * norm[used],
            ),
        ).x
        return float(
            max(residual @ residual - np.sum((residual + scaled @ step) ** 2), 0.0)
        )
