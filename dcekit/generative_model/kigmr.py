"""Knowledge-informed Gaussian mixture regression (KI-GMR)."""

from math import prod
from numbers import Integral, Real

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

from ._ki_mixture import component_log_terms, fit_joint, normal_logpdf


def _integer(value):
    return isinstance(value, Integral) and not isinstance(value, (bool, np.bool_))


def _columns(refs, columns, index_base):
    """Strings denote column labels; integers denote positions."""
    if isinstance(refs, str) or _integer(refs):
        refs = [refs]
    indices = []
    for ref in refs:
        if isinstance(ref, str) and ref in columns:
            index = columns.index(ref)
        elif _integer(ref) and 0 <= ref - index_base < len(columns):
            index = int(ref) - index_base
        else:
            raise ValueError(f'Unknown variable {ref!r} (index_base={index_base}).')
        indices.append(index)
    if not indices or len(indices) != len(set(indices)):
        raise ValueError('Supply nonempty variable lists without repeated columns.')
    return tuple(indices)


def _matrix(values, width):
    a = np.asarray(values, dtype=float)
    if a.ndim <= 1:
        a = a.reshape(-1, 1) if width == 1 else np.atleast_1d(a)[None, :]
    if a.ndim != 2 or a.shape[1] != width or not len(a) or not np.isfinite(a).all():
        raise ValueError(f'Expected finite observations with {width} column(s).')
    return a


class KIGMR(BaseEstimator):
    """Fit a joint Gaussian mixture with specified marginal independences.

    Fit the full table (inputs, intermediate variables and responses). Constrained
    variables form the input blocks of the model. Remaining columns are modeled
    by a local multivariate regression for each combination of block labels.
    Names refer to DataFrame columns. Integers refer to positions in the original
    joint table. Forward and inverse predictions use the same fitted mixture.

    Parameters
    ----------
    independent_pairs : sequence of pairs, optional
        Declare pairs such as [('temperature', 'pressure')] or [(0, 1)].
        With explicit blocks and no pairs, all pairs across blocks are independent.
        With an explicit list, only the listed cross-block pairs are constrained.
    blocks : sequence of sequences, optional
        Disjoint groups of variables. Each pair must span two groups. By default,
        each variable named in a pair forms its own block, in training-column order.
        Keep dependent coordinates (e.g. composition log-ratios) in one block.
        Supply either independent_pairs or blocks.
    block_components : int or sequence of int, optional
        One Gaussian component count per block, in block order (default one each).
        An integer assigns that count to every block.
        The joint mixture has their product, e.g. (2, 3) gives six components.
    rep : {'mean', 'mode'}, default='mean'
        predict_rep returns the conditional mixture mean or the conditional mean
        of the most probable component ('mode', as in DCEKit GMR).
    index_base : {0, 1}, default=0
        Base for all positional references, at both fit and prediction time.
    reg_covar : float, default=0.01
        Positive regularization in training-standardized units. Also sets the
        ridge penalty in the non-Bayesian local regressions.
    max_iter : int, default=250
        Maximum iterations for the joint updates and for any partial-graph
        covariance updates. Initial block GMMs use three initializations.
    tol : float, default=1e-5
        Absolute tolerance on changes in responsibilities (or free covariances).
    random_state : int or None, default=None
        Seed for initializing block mixtures.
    max_cells : int, default=2048
        Upper limit on the product of block component counts.

    Attributes
    ----------
    weights_, means_, covariances_ : ndarray
        Joint component weights, means and full covariance matrices in original
        column order and units. Fitting standardizes each column internally.
    mixture_covariance_ : ndarray of shape (n_features, n_features)
        Unconditional covariance including between-component mean variation.
        Conditioning on a target response can induce dependence between factors.
    n_components_ : int
        Number of Cartesian-product components.
    """

    _variational = False

    def __init__(self, independent_pairs=None, *, blocks=None, block_components=None,
                 rep='mean', index_base=0, reg_covar=0.01, max_iter=250, tol=1e-5,
                 random_state=None, max_cells=2048):
        self.independent_pairs = independent_pairs
        self.blocks = blocks
        self.block_components = block_components
        self.rep = rep
        self.index_base = index_base
        self.reg_covar = reg_covar
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.max_cells = max_cells

    def fit(self, X, y=None):
        """Fit complete joint observations. The optional sklearn argument y is unused."""
        data = np.asarray(X, dtype=float)
        if data.ndim != 2 or min(data.shape) < 2 or not np.isfinite(data).all():
            raise ValueError('The joint table must have at least two finite rows and two columns.')
        if not _integer(self.index_base) or self.index_base not in (0, 1):
            raise ValueError('index_base must be 0 or 1.')
        if self.rep not in ('mean', 'mode'):
            raise ValueError("rep must be 'mean' or 'mode'.")
        for name in ('max_iter', 'max_cells'):
            value = getattr(self, name)
            if not _integer(value) or value < 1:
                raise ValueError(f'{name} must be a positive integer.')
        for name in ('reg_covar', 'tol'):
            value = getattr(self, name)
            if not isinstance(value, Real) or not np.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive.')
        if self.random_state is not None and (not _integer(self.random_state) or self.random_state < 0):
            raise ValueError('random_state must be None or a nonnegative integer.')
        is_frame = isinstance(X, pd.DataFrame)
        columns = tuple(X.columns) if is_frame else tuple(range(data.shape[1]))
        if is_frame and not X.columns.is_unique:
            raise ValueError('Training column labels must be unique.')
        pairs = set()
        if self.independent_pairs is not None:
            for pair in self.independent_pairs:
                ids = _columns(pair, columns, self.index_base)
                if len(ids) != 2:
                    raise ValueError('Each independent pair must contain two distinct variables.')
                pairs.add(tuple(sorted(ids)))
        if self.blocks is None:
            blocks = [(j,) for j in sorted({i for pair in pairs for i in pair})]
        else:
            blocks = [_columns(b, columns, self.index_base) for b in self.blocks]
        flat = [i for block in blocks for i in block]
        if not blocks or len(flat) != len(set(flat)):
            raise ValueError('Supply independent pairs or nonoverlapping, nonempty blocks.')
        cross = {tuple(sorted((i, j))) for k, block in enumerate(blocks)
                 for other in blocks[k + 1:] for i in block for j in other}
        if self.independent_pairs is None:
            pairs = cross
        if not pairs.issubset(cross):
            raise ValueError('Each independent pair must span two declared blocks.')
        counts = 1 if self.block_components is None else self.block_components
        if _integer(counts):
            counts = (counts,) * len(blocks)
        else:
            try:
                counts = tuple(counts)
            except TypeError as exc:
                raise ValueError('block_components must be an integer or a sequence of counts.') from exc
        if len(counts) != len(blocks) or any(not _integer(c) or not 1 <= c <= len(data) for c in counts):
            raise ValueError('Supply one positive component count per block, at most the training size.')
        if prod(map(int, counts)) > self.max_cells:
            raise ValueError('The product of block_components exceeds max_cells.')
        weights, means, covs = fit_joint(data, blocks, pairs, counts, self._variational,
                                         self.reg_covar, self.tol, self.max_iter,
                                         np.random.default_rng(self.random_state))
        delta = means - weights @ means
        total_cov = np.einsum('k,kij->ij', weights, covs) + (delta * weights[:, None]).T @ delta
        self.weights_, self.means_, self.covariances_ = weights, means, covs
        self.mixture_covariance_ = total_cov
        self.n_features_in_, self.n_components_ = data.shape[1], len(weights)
        self.columns_, self._fit_dataframe = columns, is_frame
        if is_frame and all(isinstance(c, str) for c in columns):
            self.feature_names_in_ = np.asarray(columns, dtype=object)
        elif hasattr(self, 'feature_names_in_'):
            del self.feature_names_in_
        return self

    def _values(self, data, indices):
        if isinstance(data, pd.DataFrame) and self._fit_dataframe:
            labels = [self.columns_[i] for i in indices]
            if not data.columns.is_unique or not all(label in data.columns for label in labels):
                raise ValueError(f'Expected a DataFrame containing the columns {labels}.')
            data = data.loc[:, labels]
        return _matrix(data, len(indices))

    def _condition(self, dataset, inputs, outputs):
        check_is_fitted(self, 'weights_')
        a = list(_columns(inputs, self.columns_, self.index_base))
        b = list(_columns(outputs, self.columns_, self.index_base))
        if set(a).intersection(b):
            raise ValueError('Observed and target variables must be disjoint.')
        x = self._values(dataset, a)
        means, covs, logpdfs = [], [], []
        for mu, sigma in zip(self.means_, self.covariances_):
            aa, ab = sigma[np.ix_(a, a)], sigma[np.ix_(a, b)]
            slope = np.linalg.solve(aa, ab)
            residual = x - mu[a]
            means.append(mu[b] + residual @ slope)
            cov = sigma[np.ix_(b, b)] - ab.T @ slope
            covs.append((cov + cov.T) / 2)
            logpdfs.append(normal_logpdf(residual, aa))
        logpdfs = np.asarray(logpdfs)
        terms = np.log(self.weights_)[:, None] + logpdfs
        log_weights = terms - logsumexp(terms, axis=0)
        return np.asarray(means), np.asarray(covs), log_weights, logpdfs

    def predict_mog(self, dataset, numbers_of_input_variables, numbers_of_output_variables):
        """Return conditional means (K,N,T), covariances (K,T,T) and weights (K,N).

        K is the number of components, N the number of observations and T the
        number of target variables. Omitted variables are marginalized.
        """
        means, covs, log_weights, _ = self._condition(
            dataset, numbers_of_input_variables, numbers_of_output_variables)
        return means, covs, np.exp(log_weights)

    def predict(self, dataset, numbers_of_input_variables, numbers_of_output_variables):
        """Return maximum-weight component means, mixture means, all component means and weights."""
        means, _, weights = self.predict_mog(dataset, numbers_of_input_variables, numbers_of_output_variables)
        representative = means[weights.argmax(axis=0), np.arange(weights.shape[1])]
        return representative, np.einsum('kn,knd->nd', weights, means), means, weights

    def predict_rep(self, dataset, numbers_of_input_variables, numbers_of_output_variables):
        """Return one representative vector per query, using the chosen rep."""
        mode, mean, _, _ = self.predict(dataset, numbers_of_input_variables, numbers_of_output_variables)
        return mode if self.rep == 'mode' else mean

    def predict_logpdf(self, dataset, numbers_of_input_variables, numbers_of_output_variables,
                       estimated_results):
        """Return log p(target | observed) for aligned rows, in original units."""
        means, covs, log_weights, _ = self._condition(
            dataset, numbers_of_input_variables, numbers_of_output_variables)
        observed_targets = self._values(estimated_results,
                                        _columns(numbers_of_output_variables, self.columns_, self.index_base))
        if len(observed_targets) != means.shape[1]:
            raise ValueError('Supply one target vector per observation.')
        scores = [normal_logpdf(observed_targets - m, s) for m, s in zip(means, covs)]
        return logsumexp(log_weights + scores, axis=0)

    def predict_pdf(self, dataset, numbers_of_input_variables, numbers_of_output_variables, estimated_results):
        """Return the conditional probability density for each aligned row."""
        return np.exp(self.predict_logpdf(dataset, numbers_of_input_variables,
                                          numbers_of_output_variables, estimated_results))

    def predict_mog_pdf(self, dataset, numbers_of_input_variables, numbers_of_output_variables):
        """Extend predict_mog with component input densities, log densities and DCEKit's IoE."""
        means, covs, log_weights, logpdfs = self._condition(
            dataset, numbers_of_input_variables, numbers_of_output_variables)
        ioe = -logsumexp(log_weights + logpdfs, axis=0)
        return means, covs, np.exp(log_weights), np.exp(logpdfs), logpdfs, ioe

    def score_samples(self, X):
        """Return one log joint probability density per observation."""
        check_is_fitted(self, 'weights_')
        joint = self._values(X, range(self.n_features_in_))
        return logsumexp(component_log_terms(joint, self.weights_, self.means_, self.covariances_), axis=1)
