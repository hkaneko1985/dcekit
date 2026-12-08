"""Fitting routines for knowledge-informed Gaussian mixture regression."""

from itertools import product

import numpy as np
from scipy.linalg import block_diag, solve_triangular
from scipy.special import digamma, softmax
from sklearn.mixture import GaussianMixture


def normal_logpdf(residuals, covariance):
    """Gaussian log density for each row, given its residual from the mean."""
    lower = np.linalg.cholesky(covariance)
    whitened = solve_triangular(lower, residuals.T, lower=True, check_finite=False)
    squared = np.einsum('ij,ij->j', whitened, whitened)
    return -(squared + residuals.shape[1] * np.log(2 * np.pi)) / 2 - np.log(lower.diagonal()).sum()


def component_log_terms(x, weights, means, covariances):
    return np.column_stack([
        np.log(w) + normal_logpdf(x - m, s)
        for w, m, s in zip(weights, means, covariances)
    ])


def _block_mixture(x, count, reg, rng):
    if count == 1:
        covariance = np.atleast_2d(np.cov(x, rowvar=False, ddof=0)) + reg * np.eye(x.shape[1])
        return np.ones(1), x.mean(axis=0, keepdims=True), covariance[None, :, :]
    fitted = GaussianMixture(
        n_components=count, covariance_type='full', n_init=3, reg_covar=reg,
        random_state=int(rng.integers(2**31 - 1)),
    ).fit(x)
    return fitted.weights_, fitted.means_, fitted.covariances_


def _combine_blocks(mixtures, labels):
    """Use product weights and share block parameters across other labels."""
    weights = np.prod([w[labels[:, b]] for b, (w, _, _) in enumerate(mixtures)], axis=0)
    means = np.concatenate([m[labels[:, b]] for b, (_, m, _) in enumerate(mixtures)], axis=1)
    covs = np.array([
        block_diag(*(cov[index] for (_, _, cov), index in zip(mixtures, label)))
        for label in labels
    ])
    return weights / weights.sum(), means, covs


def _covariance_step(covariance, scatter, free):
    # Ascend in correlation coordinates, holding all specified entries fixed.
    scales = np.sqrt(np.diag(covariance))
    factor = np.outer(scales, scales)
    correlation = covariance / factor
    scatter = scatter / factor
    precision = np.linalg.inv(correlation)
    direction = precision @ scatter @ precision - precision
    direction = np.where(free, (direction + direction.T) / 2, 0)
    step = 1 / max(1, np.linalg.norm(direction))
    old = np.linalg.slogdet(correlation)[1] + np.trace(precision @ scatter)
    for _ in range(30):
        trial = correlation + step * direction
        if np.linalg.eigvalsh(trial)[0] > 1e-6:
            objective = np.linalg.slogdet(trial)[1] + np.trace(np.linalg.solve(trial, scatter))
            if objective <= old:
                return covariance + step * direction * factor
        step *= 0.5
    return covariance


def _fit_free_covariances(u, weights, means, covs, free, reg, tol, max_iter):
    ridge = reg * np.eye(u.shape[1])
    for _ in range(max_iter):
        responsibilities = softmax(component_log_terms(u, weights, means, covs), axis=1)
        updated = covs.copy()
        for h, r in enumerate(responsibilities.T):
            if r.sum() >= 1e-8:
                residual = u - means[h]
                scatter = residual.T @ (r[:, None] * residual) / r.sum() + ridge
                updated[h] = _covariance_step(covs[h], scatter, free)
        delta = np.max(np.abs(updated - covs))
        covs = updated
        if delta < tol:
            break
    return covs


def _regress(design, response, responsibilities, variational, reg):
    """Local regressions; the intercept-only case updates an input block."""
    p, q = design.shape[1], response.shape[1]
    prior_precision = (0.1 if variational else reg) * np.eye(p)
    coefs, covs, scores = [], [], []
    for r in responsibilities.T:
        count = r.sum()
        precision = prior_precision + design.T @ (r[:, None] * design)
        coef = np.linalg.solve(precision, design.T @ (r[:, None] * response))
        residual = response - design @ coef
        scatter = residual.T @ (r[:, None] * residual) + coef.T @ prior_precision @ coef
        if variational:
            scale = (scatter + scatter.T) / 2 + 0.25 * np.eye(q)
            df = q + 2 + count
            covariance = scale / (df - q - 1)
            elogdet = np.sum(digamma((df - np.arange(q)) / 2)) + q * np.log(2) - np.linalg.slogdet(scale)[1]
            leverage = np.einsum('ij,ij->i', design @ np.linalg.inv(precision), design)
            mahal = np.einsum('ij,ij->i', residual @ np.linalg.inv(scale), residual)
            score = (elogdet - q * np.log(2 * np.pi) - df * mahal - q * leverage) / 2
        else:
            covariance = (scatter + reg * np.eye(q)) / (count + reg)
            covariance = (covariance + covariance.T) / 2
            score = normal_logpdf(residual, covariance)
        coefs.append(coef)
        covs.append(covariance)
        scores.append(score)
    return np.asarray(coefs), np.asarray(covs), np.column_stack(scores)


def _update_blocks(block_data, counts, labels, responsibilities):
    mixtures = []
    scores = np.zeros_like(responsibilities)
    intercept = np.ones((len(responsibilities), 1))
    for b, (x, count) in enumerate(zip(block_data, counts)):
        pooled = np.column_stack([
            responsibilities[:, labels[:, b] == j].sum(axis=1) for j in range(count)
        ])
        alpha = 1.0 + pooled.sum(axis=0)
        coef, cov, expected = _regress(intercept, x, pooled, True, 0)
        mixtures.append((alpha / alpha.sum(), coef[:, 0, :], cov))
        scores += (expected + digamma(alpha) - digamma(alpha.sum()))[:, labels[:, b]]
    return _combine_blocks(mixtures, labels), scores


def fit_joint(data, blocks, pairs, counts, variational, reg, tol, max_iter, rng):
    """Fit the joint model and restore input units and original column order."""
    center, scale = data.mean(axis=0), data.std(axis=0)
    if np.any(scale == 0):
        raise ValueError('Remove constant columns before fitting.')
    z = (data - center) / scale
    anchor = [j for block in blocks for j in block]
    others = [j for j in range(z.shape[1]) if j not in anchor]
    block_data = [z[:, block] for block in blocks]
    u = z[:, anchor]
    labels = np.asarray(list(product(*(range(c) for c in counts))))
    weights, means, covs = _combine_blocks(
        [_block_mixture(x, k, reg, rng) for x, k in zip(block_data, counts)], labels
    )
    group = np.repeat(np.arange(len(blocks)), [len(block) for block in blocks])
    free = np.not_equal.outer(group, group)
    for i, j in pairs:
        a, b = anchor.index(i), anchor.index(j)
        free[a, b] = free[b, a] = False
    joint_vb = variational and not free.any()
    if free.any():
        covs = _fit_free_covariances(u, weights, means, covs, free, reg, tol, max_iter)
    terms = component_log_terms(u, weights, means, covs)
    responsibilities = softmax(terms, axis=1)
    if others or joint_vb:
        design = np.column_stack((np.ones(len(z)), u))
        for _ in range(max_iter):
            if joint_vb:
                (weights, means, covs), terms = _update_blocks(block_data, counts, labels, responsibilities)
            scores = terms
            if others:
                betas, noise, local_scores = _regress(design, z[:, others], responsibilities, variational, reg)
                scores = terms + local_scores
            updated = softmax(scores, axis=1)
            if np.max(np.abs(updated - responsibilities)) < tol:
                break
            responsibilities = updated
    if others:
        joint_means, joint_covs = [], []
        for m, s, beta, psi in zip(means, covs, betas, noise):
            slope = beta[1:]
            cross = s @ slope
            joint_means.append(np.r_[m, beta[0] + m @ slope])
            joint_covs.append(np.block([[s, cross], [cross.T, slope.T @ cross + psi]]))
        means, covs = np.asarray(joint_means), np.asarray(joint_covs)
    order = np.argsort(anchor + others)
    means = means[:, order] * scale + center
    covs = covs[:, order][:, :, order] * np.outer(scale, scale)
    return weights, means, (covs + covs.transpose(0, 2, 1)) / 2
