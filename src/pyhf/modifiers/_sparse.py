"""
Sparse evaluation of the combined modifiers.

The combined modifiers are evaluated as dense tensors of shape (n_modifiers,
n_global_samples, n_alphas, n_global_bins), in which every modifier is applied to
every bin of every sample and the elements it does not affect are no-ops. For models
with many samples and many modifiers that each affect only some of them almost all of
the elements are no-ops. It is then much faster to compute only the active elements
and to reduce them over the modifiers directly.
"""

import numpy as np

from pyhf.tensor.manager import get_backend


class _SegmentReducer:
    """
    Sum or multiply the rows of a tensor that belong to the same segment.

    Rows are combined in pairs until there is one left per segment, which only needs
    indexing and addition or multiplication. In contrast to evaluating a product as the
    exponential of a sum of logarithms, this is also valid for factors that are zero or
    negative, and has well defined gradients.
    """

    def __init__(self, segments, n_segments, op_code):
        """
        Args:
            segments (:obj:`numpy.ndarray`): The index of the segment each row belongs to.
            n_segments (:obj:`int`): The number of segments. A segment without any rows
             is given the identity element of the operation.
            op_code (:obj:`str`): Either ``"addition"`` or ``"multiplication"``.
        """
        self._multiply = op_code == "multiplication"
        self._order = np.argsort(segments, kind="stable")
        segments = segments[self._order]

        self._pairs = []
        while np.any(segments[1:] == segments[:-1]):
            rows = np.arange(len(segments))
            is_first = np.concatenate([[True], segments[1:] != segments[:-1]])
            position = rows - np.maximum.accumulate(np.where(is_first, rows, 0))
            left = rows[position % 2 == 0]
            # the partner is the next row if that is in the same segment, and otherwise
            # the identity element, which gets appended as the last row
            right = np.full(len(left), len(segments))
            has_next = left + 1 < len(segments)
            has_partner = has_next.copy()
            has_partner[has_next] = (
                segments[left[has_next] + 1] == segments[left[has_next]]
            )
            right[has_partner] = left[has_partner] + 1
            self._pairs.append((left, right))
            segments = segments[left]

        self._scatter = np.full(n_segments, len(segments))
        self._scatter[segments] = np.arange(len(segments))

    def __call__(self, rows):
        """
        Args:
            rows (:obj:`tensor`): Tensor of shape (n_rows, n_alphas).

        Returns:
            tensor: Tensor of shape (n_segments, n_alphas).
        """
        tensorlib, _ = get_backend()
        identity_shape = (1, tensorlib.shape(rows)[1])
        identity = (
            tensorlib.ones(identity_shape)
            if self._multiply
            else tensorlib.zeros(identity_shape)
        )

        rows = tensorlib.gather(rows, self._order)
        for left, right in self._pairs:
            padded = tensorlib.concatenate([rows, identity])
            lhs, rhs = tensorlib.gather(padded, left), tensorlib.gather(padded, right)
            rows = lhs * rhs if self._multiply else lhs + rhs
        return tensorlib.gather(tensorlib.concatenate([rows, identity]), self._scatter)


class SparseModifier:
    """
    Evaluate a combined modifier for its active elements only.

    The result of :meth:`apply` is already reduced over the modifiers, so it has shape
    (1, n_global_samples, n_alphas, n_global_bins), and otherwise gives the same
    expected data as the result of the ``apply`` of the combined modifier.
    """

    def __init__(self, modifier, mask):
        """
        Args:
            modifier: The combined modifier.
            mask (:obj:`numpy.ndarray`): Boolean array of shape (n_modifiers,
             n_global_samples, n_global_bins) that is true for the active elements.
        """
        _, self._n_samples, self._n_bins = mask.shape
        modifier_idx, sample_idx, bin_idx = np.nonzero(mask)
        self._active_values = modifier.active_values(modifier_idx, sample_idx, bin_idx)
        self._reduce = _SegmentReducer(
            sample_idx * self._n_bins + bin_idx,
            self._n_samples * self._n_bins,
            modifier.op_code,
        )

    def apply(self, pars):
        """
        Returns:
            modification tensor: Shape (1, n_global_samples, n_alphas, n_global_bin)
        """
        tensorlib, _ = get_backend()
        reduced = self._reduce(self._active_values(pars))
        return tensorlib.einsum(
            "sba->sab",
            tensorlib.reshape(reduced, (self._n_samples, self._n_bins, -1)),
        )[None]


def make_sparse_modifiers(modifiers, config):
    """
    Create the sparse counterparts of the combined modifiers of a model.

    Args:
        modifiers (:obj:`dict`): The combined modifiers by modifier type.
        config (:class:`~pyhf.pdf._ModelConfig`): The model configuration.

    Returns:
        dict: The :class:`SparseModifier` by modifier type. Modifier types that do
        not support it, such as custom modifiers, are left out.
    """
    shape = (len(config.samples), sum(config.channel_nbins.values()))
    n_modifiers = {
        key: sum(mtype == key for _, mtype in config.modifiers) for key in modifiers
    }
    return {
        key: SparseModifier(
            modifier, np.asarray(modifier.mask, dtype=bool).reshape(-1, *shape)
        )
        for key, modifier in modifiers.items()
        if n_modifiers[key] and hasattr(modifier, "active_values")
    }
