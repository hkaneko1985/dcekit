"""Knowledge-informed variational Bayesian Gaussian mixture regression."""

from .kigmr import KIGMR


class KIVBGMR(KIGMR):
    """KI-VBGMR with the same parameters and conditional prediction API as KIGMR.

    With fully independent blocks, joint responsibilities update the Dirichlet
    block weights, input Gaussian parameters and local regression posteriors.
    Predictions use a Gaussian mixture at the posterior mean parameters. For a
    partial independence graph the input mixture uses point estimates, and the
    response regressions use variational updates.
    """

    _variational = True
