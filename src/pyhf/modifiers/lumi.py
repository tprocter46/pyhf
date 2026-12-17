import logging
from functools import partial

from pyhf import events, get_backend
from pyhf.parameters import ParamViewer

log = logging.getLogger(__name__)


def required_parset(_sample_data, _modifier_data):
    return {
        "paramset_type": "constrained_by_normal",
        "n_parameters": 1,
        "is_scalar": True,
        "inits": None,  # lumi
        "bounds": None,  # (0, 10*lumi)
        "fixed": False,
        "auxdata": None,  # lumi
        "sigmas": None,  # lumi * lumirelerror
    }


class lumi_builder:
    """Builder class for collecting lumi modifier data"""

    is_shared = True

    def __init__(self, config):
        self.builder_data = {}
        self.config = config
        self.required_parsets = {}

    def collect(self, thismod, nom):
        maskval = bool(thismod)
        mask = [maskval] * len(nom)
        return {"mask": mask}

    def append(self, key, channel, sample, thismod, defined_samp):
        self.builder_data.setdefault(key, {}).setdefault(sample, {}).setdefault(
            "data", {"mask": []}
        )
        nom = (
            defined_samp["data"]
            if defined_samp
            else [0.0] * self.config.channel_nbins[channel]
        )
        moddata = self.collect(thismod, nom)
        self.builder_data[key][sample]["data"]["mask"] += moddata["mask"]
        if thismod:
            self.required_parsets.setdefault(
                thismod["name"],
                [required_parset(defined_samp["data"], thismod["data"])],
            )

    def finalize(self):
        return self.builder_data


class lumi_combined:
    name = "lumi"
    op_code = "multiplication"

    def __init__(self, modifiers, pdfconfig, builder_data, batch_size=None):
        self.batch_size = batch_size

        keys = [f"{mtype}/{m}" for m, mtype in modifiers]
        lumi_mods = [m for m, _ in modifiers]

        parfield_shape = (
            (self.batch_size, pdfconfig.npars)
            if self.batch_size
            else (pdfconfig.npars,)
        )
        self.param_viewer = ParamViewer(parfield_shape, pdfconfig.par_map, lumi_mods)

        self._lumi_mask = [
            [[builder_data[m][s]["data"]["mask"]] for s in pdfconfig.samples]
            for m in keys
        ]
        self._precompute()
        events.subscribe("tensorlib_changed")(self._precompute)

    def _precompute(self):
        if not self.param_viewer.index_selection:
            return
        tensorlib, _ = get_backend()
        self.lumi_mask = tensorlib.tile(
            tensorlib.astensor(self._lumi_mask), (1, 1, self.batch_size or 1, 1)
        )
        self.lumi_mask_bool = tensorlib.astensor(self.lumi_mask, dtype="bool")
        self.lumi_default = tensorlib.ones(self.lumi_mask.shape)

    @property
    def mask(self):
        """Mask of the active elements: (n_modifiers, n_global_samples, 1, n_global_bins)"""
        return self._lumi_mask

    def active_values(self, modifier_idx, _sample_idx, _bin_idx):
        """
        Returns:
            callable: Function of the parameters that gives the factors for the given
            elements only. Shape (n_elements, n_alphas)
        """
        return partial(self._active_values, modifier_idx)

    def _active_values(self, modifier_idx, pars):
        tensorlib, _ = get_backend()
        factors = self.param_viewer.get(pars)
        return tensorlib.gather(
            tensorlib.reshape(factors, (-1, self.batch_size or 1)), modifier_idx
        )

    def apply(self, pars):
        """
        Returns:
            modification tensor: Shape (n_modifiers, n_global_samples, n_alphas, n_global_bin)
        """
        if not self.param_viewer.index_selection:
            return None

        tensorlib, _ = get_backend()
        lumis = self.param_viewer.get(pars)
        if self.batch_size is None:
            results_lumi = tensorlib.einsum("msab,x->msab", self.lumi_mask, lumis)
        else:
            results_lumi = tensorlib.einsum("msab,xa->msab", self.lumi_mask, lumis)

        return tensorlib.where(self.lumi_mask_bool, results_lumi, self.lumi_default)
