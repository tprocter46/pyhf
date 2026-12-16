"""SciPy Least Squares Optimizer Class."""

import numpy as np
import scipy

from pyhf import exceptions
from pyhf.optimize._residuals import Residuals, supports_residuals
from pyhf.optimize.mixins import OptimizerMixin
from pyhf.tensor.manager import get_backend

# The tolerance is relative to the sum of squares, which can be 0 at the minimum,
# e.g. for Asimov data. A constant residual makes it an absolute one in that case.
_CONSTANT_RESIDUAL = 10.0


class scipy_least_squares_optimizer(OptimizerMixin):
    r"""
    Optimizer that uses :func:`scipy.optimize.least_squares`.

    The likelihood of a HistFactory model can be written exactly as a sum of squares, of the deviance residuals of its
    Poisson terms and the pulls of its Gaussian terms. The minimizer then has an estimate of the full curvature of the
    likelihood. This makes it robust for models whose parameters have very different uncertainties, with all backends.

    It can only minimize :func:`pyhf.infer.mle.twice_nll`.
    """

    __slots__ = ["name", "solver_options", "tolerance"]

    def __init__(self, *args, **kwargs):
        """
        Initialize the scipy_least_squares_optimizer.

        See :class:`pyhf.optimize.mixins.OptimizerMixin` for other configuration options.

        Args:
            tolerance (:obj:`float`): change of :func:`~pyhf.infer.mle.twice_nll` for termination, relative to the sum of squares plus
              100. Default is ``1e-7``.
            solver_options (:obj:`dict`): additional options of :func:`scipy.optimize.least_squares`.
        """
        self.name = "scipy_least_squares"
        self.tolerance = kwargs.pop("tolerance", 1e-7)
        self.solver_options = kwargs.pop("solver_options", {})
        super().__init__(*args, **kwargs)

    def _fit(
        self, objective, data, pdf, init_pars, par_bounds, fixed_vals, options, **kwargs
    ):
        if not supports_residuals(objective, pdf):
            msg = "The scipy_least_squares optimizer can only minimize pyhf.infer.mle.twice_nll for a pyhf.Model. Use a different optimizer, e.g. scipy."
            raise exceptions.Unsupported(msg)
        if kwargs.get("do_scale"):
            msg = "The scipy_least_squares optimizer does not support do_scale."
            raise exceptions.Unsupported(msg)

        options = dict(options)
        maxiter = options.pop("maxiter", self.maxiter)
        verbose = options.pop("verbose", self.verbose)
        tolerance = options.pop("tolerance", self.tolerance)
        solver_options = options.pop("solver_options", self.solver_options)
        if options:
            msg = f"Unsupported options were passed in: {list(options)}."
            raise exceptions.Unsupported(msg)

        tensorlib, _ = get_backend()
        residuals = Residuals(data, pdf, init_pars, par_bounds, fixed_vals)
        if len(residuals.free):
            result = scipy.optimize.least_squares(
                lambda pars: np.append(residuals(pars), _CONSTANT_RESIDUAL),
                residuals.x0,
                jac=lambda pars: np.pad(residuals.jacobian(pars), ((0, 1), (0, 0))),
                bounds=(residuals.lower, residuals.upper),
                **{
                    "x_scale": "jac",
                    "ftol": tolerance,
                    "xtol": 1e-12,
                    "gtol": 1e-12,
                    "max_nfev": maxiter,
                    "verbose": int(verbose),
                    **solver_options,
                },
            )
        else:
            result = scipy.optimize.OptimizeResult(
                x=residuals.x0,
                success=True,
                nfev=0,
                message="All parameters are fixed.",
            )
        result.x = residuals.all_pars(result.x)
        result.fun = float(objective(tensorlib.astensor(result.x), data, pdf)[0])
        self._assert_success(result)
        return result, tensorlib.astensor
