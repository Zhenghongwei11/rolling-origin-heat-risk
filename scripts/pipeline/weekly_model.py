"""Seasonal features and likelihood for weekly mortality counts."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp

SUPPRESSED_COUNTS = np.arange(1, 10)


def seasonal_terms(mmwr_week: np.ndarray) -> np.ndarray:
    week = np.asarray(mmwr_week, dtype=float)
    omega = 2.0 * np.pi * week / 52.0
    return np.column_stack([np.sin(omega), np.cos(omega)])


def fit_count_risk(train: np.ndarray, test: np.ndarray, deaths: np.ndarray) -> tuple[np.ndarray, float]:
    """Fit Poisson means using the total probability of 1–9 for suppressed counts."""
    observed = np.isfinite(deaths)
    x = np.column_stack([np.ones(len(train)), train])
    z = np.r_[1, test]
    log_factorial = gammaln(SUPPRESSED_COUNTS + 1)
    penalty = np.r_[np.zeros(3), np.ones(x.shape[1] - 3)]

    def objective(beta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = x @ beta
        mu = np.exp(eta)
        ll = -mu.copy()
        ll[observed] += deaths[observed] * eta[observed] - gammaln(deaths[observed] + 1)
        expected = deaths.copy()
        scores = eta[~observed, None] * SUPPRESSED_COUNTS - log_factorial
        normalization = logsumexp(scores, axis=1)
        ll[~observed] += normalization
        expected[~observed] = np.exp(scores - normalization[:, None]) @ SUPPRESSED_COUNTS
        return float(-ll.sum() + 0.5 * (penalty * beta**2).sum()), x.T @ (mu - expected) + penalty * beta

    initial = np.zeros(x.shape[1])
    initial[0] = np.log(max(1.0, float(np.nanmean(deaths))))
    fitted = minimize(objective, initial, jac=True, method="L-BFGS-B", bounds=[(-12, 12)] * len(initial))
    if not fitted.success:
        raise ValueError(f"The suppressed-count Poisson model failed to converge: {fitted.message}")
    return np.exp(x @ fitted.x), float(np.exp(z @ fitted.x))
