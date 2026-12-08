"""Forward and direct inverse prediction for two independently assigned factors.

独立なペアを2組指定する例
学習表の列が [x1, x2, x3, y] のとき、x1 と x2、x2 と x3 の独立性は
    independent_pairs=[('x1', 'x2'), ('x2', 'x3')]
と書きます。列番号（0始まり）なら independent_pairs=[(0, 1), (1, 2)] です。
両方の組に x2 を指定できます。残る x1 と x3 の共分散はデータから推定します。
block_components はブロックごとの成分数です。この例で各変数を2成分に
する場合は block_components=(2, 2, 2) と指定します。

This script runs the one-pair example. For a worked two-pair example with
a correlated third factor, see demo_kivbgmr.py.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from dcekit.generative_model import KIGMR


def response(x1, x2):
    return 0.65 * x1**2 + 1.2 * np.sin(1.4 * x2) + 0.35 * x1 * x2


def observations(n, seed):
    rng = np.random.default_rng(seed)
    left1, left2 = rng.random((2, n)) < 0.5
    x1 = np.where(left1, -1.5, 1.5) + rng.normal(0, 0.45, n)
    x2 = np.where(left2, -1.3, 1.3) + rng.normal(0, 0.50, n)
    y = response(x1, x2) + rng.normal(0, 0.35, n)
    return pd.DataFrame({'x1': x1, 'x2': x2, 'y': y})


def show_predictions(model, train, test, predicted_y, inverse_x, inverse_logpdf):
    # Multiple input settings can give the same y. Evaluate the selected setting
    # with the known response function, and the whole inverse density by log loss.
    achieved_y = response(inverse_x[:, 0], inverse_x[:, 1])
    print('Training sample covariance of x1 and x2:', train.cov().loc['x1', 'x2'])
    print('Fitted marginal covariance of x1 and x2:', model.mixture_covariance_[0, 1])
    show_prediction_results(test['y'].to_numpy(), predicted_y, achieved_y, inverse_logpdf)


def show_prediction_results(observed_y, predicted_y, achieved_y, inverse_logpdf):
    print('Forward R2: {:.4f}, RMSE: {:.4f}, MAE: {:.4f}'.format(
        r2_score(observed_y, predicted_y), np.sqrt(mean_squared_error(observed_y, predicted_y)),
        mean_absolute_error(observed_y, predicted_y)))
    print('Mean inverse negative log-likelihood: {:.4f}'.format(-inverse_logpdf.mean()))
    print('RMSE of the response at the proposed settings: {:.4f}'.format(
        np.sqrt(mean_squared_error(observed_y, achieved_y))))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
    for ax, values, xlabel, ylabel in [
        (axes[0], predicted_y, 'Observed y', 'Predicted y'),
        (axes[1], achieved_y, 'Target y', 'Response at proposed x'),
    ]:
        bounds = [min(observed_y.min(), values.min()), max(observed_y.max(), values.max())]
        ax.scatter(observed_y, values, s=12, alpha=0.5)
        ax.plot(bounds, bounds, color='black', linewidth=1)
        ax.set(xlabel=xlabel, ylabel=ylabel, xlim=bounds, ylim=bounds, aspect='equal')
    plt.show()


if __name__ == '__main__':
    train, test = observations(24, 100), observations(200, 101)
    x, y = ['x1', 'x2'], ['y']
    # One mixture per factor, two labels per mixture (four joint components).
    model = KIGMR(independent_pairs=[('x1', 'x2')], block_components=(2, 2), random_state=100)
    model.fit(train)  # The model handles scaling and returns predictions in input units.
    predicted_y = model.predict_rep(test[x], x, y)[:, 0]
    # Choose the mean of the highest-weight inverse component as one candidate.
    inverse_x, _, _, _ = model.predict(test[y], y, x)
    logpdf = model.predict_logpdf(test[y], y, x, test[x])
    show_predictions(model, train, test, predicted_y, inverse_x, logpdf)
