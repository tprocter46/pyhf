"""JAX Backend Function Shim."""

import logging
from functools import partial

import jax
import jax.numpy as jnp

from pyhf import get_backend
from pyhf.tensor.common import _TensorViewer

log = logging.getLogger(__name__)


def _final_objective(
    pars, data, fixed_values, fixed_idx, variable_idx, do_stitch, objective, pdf
):
    log.debug("jitting function")
    tensorlib, _ = get_backend()
    pars = tensorlib.astensor(pars)
    if do_stitch:
        tv = _TensorViewer([fixed_idx, variable_idx])
        constrained_pars = tv.stitch(
            [tensorlib.astensor(fixed_values, dtype="float"), pars]
        )
    else:
        constrained_pars = pars
    return objective(constrained_pars, data, pdf)[0]


_jitted_objective_and_grad = jax.jit(
    jax.value_and_grad(_final_objective, argnums=0), static_argnums=(3, 4, 5, 6, 7)
)

_jitted_objective = jax.jit(_final_objective, static_argnums=(3, 4, 5, 6, 7))


def _final_hessian_diagonal(pars, *args):
    def gradient(pars):
        return jax.grad(_final_objective)(pars, *args)

    def diagonal_element(index):
        direction = jnp.zeros_like(pars).at[index].set(1.0)
        return jax.jvp(gradient, (pars,), (direction,))[1][index]

    # One element at a time: jax.hessian evaluates the model for all parameters
    # simultaneously, which can need many GB of memory for large models
    return jax.lax.map(diagonal_element, jnp.arange(pars.shape[0]))


_jitted_hessian_diagonal = jax.jit(
    _final_hessian_diagonal, static_argnums=(3, 4, 5, 6, 7)
)


def hessian_diagonal(objective, data, pdf, pars, jit_pieces):
    """
    Compute the diagonal of the Hessian matrix of the objective function.

    Args:
        objective (:obj:`func`): objective function
        data (:obj:`list`): observed data
        pdf (~pyhf.pdf.Model): The statistical model adhering to the schema model.json
        pars (:obj:`tensor`): the minimizer parameters to evaluate it at
        jit_pieces (:obj:`dict`): see :func:`pyhf.optimize.common.shim`

    Returns:
        tensor: The second derivative with respect to each of the minimizer parameters.
    """
    return _jitted_hessian_diagonal(
        pars,
        data,
        jit_pieces["fixed_values"],
        tuple(jit_pieces["fixed_idx"]),
        tuple(jit_pieces["variable_idx"]),
        jit_pieces["do_stitch"],
        objective,
        pdf,
    )


@partial(jax.jit, static_argnums=0)
def expected_data(pdf, pars):
    """Compute the expected data of the model."""
    return pdf.expected_data(pars)


@partial(jax.jit, static_argnums=0)
def expected_data_jacobian(pdf, pars):
    """Compute the derivatives of the expected data with respect to each of the parameters."""

    def column(direction):
        return jax.jvp(pdf.expected_data, (pars,), (direction,))[1]

    # In batches, to limit the memory for large models
    return jax.lax.map(column, jnp.eye(pars.shape[0]), batch_size=16).T


def wrap_objective(objective, data, pdf, _stitch_pars, do_grad=False, jit_pieces=None):
    """
    Wrap the objective function for the minimization.

    Args:
        objective (:obj:`func`): objective function
        data (:obj:`list`): observed data
        pdf (~pyhf.pdf.Model): The statistical model adhering to the schema model.json
        stitch_pars (:obj:`func`): callable that stitches parameters, see :func:`pyhf.optimize.common.shim`.
        do_grad (:obj:`bool`): enable autodifferentiation mode. Default is off.

    Returns:
        objective_and_grad (:obj:`func`): tensor backend wrapped objective,gradient pair
    """
    # NB: tuple arguments that need to be hashable (static_argnums)
    if do_grad:

        def func(pars):
            # need to convert to tuple to make args hashable
            return _jitted_objective_and_grad(
                pars,
                data,
                jit_pieces["fixed_values"],
                tuple(jit_pieces["fixed_idx"]),
                tuple(jit_pieces["variable_idx"]),
                jit_pieces["do_stitch"],
                objective,
                pdf,
            )

    else:

        def func(pars):
            # need to convert to tuple to make args hashable
            return _jitted_objective(
                pars,
                data,
                jit_pieces["fixed_values"],
                tuple(jit_pieces["fixed_idx"]),
                tuple(jit_pieces["variable_idx"]),
                jit_pieces["do_stitch"],
                objective,
                pdf,
            )

    return func
