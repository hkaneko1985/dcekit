"""KI-VBGMR with two independent pairs and one free input correlation.

x2 is generated independently of (x1, x3). The model receives the pairs
(x1, x2) and (x2, x3). It estimates the correlation of (x1, x3) from the
training data. Change rho below to see how the free estimate responds.
"""

import numpy as np
import pandas as pd

from dcekit.generative_model import KIVBGMR
from demo_kigmr import show_prediction_results


def response(x1, x2, x3):
    return x1 + 0.6 * x3 + 0.4 * x2**2 + 0.5 * x1 * x2


def observations(n, seed, rho):
    rng = np.random.default_rng(seed)
    x1, error = rng.standard_normal((2, n))
    x3 = rho * x1 + np.sqrt(1 - rho**2) * error
    x2 = rng.choice([-1.5, 1.5], size=n) + rng.normal(0, 0.35, n)
    y = response(x1, x2, x3) + rng.normal(0, 0.25, n)
    return pd.DataFrame({'x1': x1, 'x2': x2, 'x3': x3, 'y': y})


if __name__ == '__main__':
    rho = 0.8  # Population correlation of x1 and x3; used only to generate and describe the data.
    train, test = observations(120, 100, rho), observations(200, 101, rho)
    x, y = ['x1', 'x2', 'x3'], ['y']
    independent_pairs = [('x1', 'x2'), ('x2', 'x3')]
    # x1 and x3 have Gaussian marginals. The two labels of x2 represent its two peaks.
    model = KIVBGMR(independent_pairs=independent_pairs, block_components=(1, 2, 1),
                    random_state=100)
    model.fit(train)

    # All three columns below are marginal correlations, before conditioning on y.
    sample_corr = train[x].corr()
    covariance = model.mixture_covariance_
    std = np.sqrt(np.diag(covariance))
    fitted_corr = pd.DataFrame(covariance / np.outer(std, std),
                               index=train.columns, columns=train.columns)
    print('Marginal input correlations')
    print('Pair      Constraint     Population    Training    Fitted')
    population_correlations = {('x1', 'x2'): 0.0, ('x2', 'x3'): 0.0, ('x1', 'x3'): rho}
    for (a, b), population in population_correlations.items():
        status = 'independent' if (a, b) in independent_pairs else 'free'
        print(f'{a}-{b:<4}  {status:<11}  {population:10.3f}'
              f'  {sample_corr.loc[a, b]:10.3f}  {fitted_corr.loc[a, b]:8.3f}')

    predicted_y = model.predict_rep(test[x], x, y)[:, 0]
    inverse_x, _, _, _ = model.predict(test[y], y, x)
    inverse_logpdf = model.predict_logpdf(test[y], y, x, test[x])
    achieved_y = response(*inverse_x.T)
    show_prediction_results(test['y'].to_numpy(), predicted_y, achieved_y, inverse_logpdf)
