"""Fit regional count models and compare outreach rules in calendar order."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import gammaln, logsumexp, digamma
from scipy.optimize import minimize
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
keys = ["region", "mmwr_year", "mmwr_week"]
rg = ["South", "West"]
Y = range(2021, 2026)


def flags(ds, t):
    h = np.array(ds) >= t
    return h, h & np.r_[False, ~h[:-1]]


def altfit(X, T, y, nb=False, trend=True, penalty=1.0):
    if not trend:
        X = np.delete(X, 3, axis=1)
        T = np.delete(T, 3, axis=1)
    k = np.arange(0, int(max(9, np.nanmax(y))) + 1)
    valid = np.where(np.isnan(y[:, None]), (k >= 1) & (k <= 9), y[:, None] == k)
    g = np.where(valid, -gammaln(k + 1), -np.inf)

    def obj(b):
        beta = b[:-1] if nb else b
        lp = X @ beta
        mu = np.exp(lp)
        pen = 0.5 * penalty * sum(beta[3:] ** 2)
        if nb:
            r = np.exp(b[-1])
            L = np.logaddexp(lp, b[-1])
            logp = (
                g
                + gammaln(k + r)
                - gammaln(r)
                + r * (b[-1] - L[:, None])
                + k * (lp - L)[:, None]
            )
        else:
            logp = g + lp[:, None] * k - mu[:, None]
        logZ = logsumexp(logp, axis=1)
        w = np.exp(logp - logZ[:, None])
        m = w @ k
        grad = (
            X.T @ ((mu - m) * (r / (mu + r) if nb else 1))
            + np.r_[0, 0, 0, penalty * beta[3:]]
        )
        if nb:
            grad = np.r_[
                grad,
                -r
                * np.sum(
                    w @ digamma(k + r) - digamma(r) + b[-1] - L + 1 - (r + m) / (r + mu)
                ),
            ]
        return -sum(logZ) + pen, grad

    ans = minimize(
        obj,
        np.zeros(X.shape[1] + int(nb)),
        method="L-BFGS-B",
        jac=True,
        bounds=[(-12, 12)] * X.shape[1] + ([(-6, 9)] if nb else []),
        options={"ftol": 1e-13, "maxiter": 2000},
    )
    assert ans.success, ans.message
    return np.exp(T @ (ans.x[:-1] if nb else ans.x)), ans.x


def evaluate(F, scenario="base", nb=False, trend=True, penalty=1):
    O = []
    for r in rg:
        a = F[F.region == r].copy()
        if scenario != "base":
            affected = a.w92.isna()
            a.loc[affected, "deaths"] = (
                a.deaths.fillna(1 if scenario == "low" else 9)
                - (9 if scenario == "low" else 1)
            ).clip(lower=0)[affected]
        for y in Y:
            tr = a[a.mmwr_year <= y - 2]
            te = a[a.mmwr_year == y].copy()
            last = a[a.mmwr_year < y]
            te["bias"] = (last.fc - last.obs).mean() if y > 2021 else 0
            te["forecast"] = te.fc - te.bias
            t = np.quantile(tr.deaths.fillna(1), 0.9, method="higher")
            assert t > 9 and t == np.quantile(tr.deaths.fillna(9), 0.9, method="higher")
            te["th"] = t
            te["high"], te["start"] = flags(te.deaths, t)

            def X(z):
                w = 2 * np.pi * z.mmwr_week / 52
                return np.c_[
                    np.ones(len(z)),
                    np.sin(w),
                    np.cos(w),
                    z.mmwr_year - tr.mmwr_year.mean(),
                ]

            for j, (train, test) in enumerate(
                [(None, None), ("prior", "prior"), ("obs", "forecast")]
            ):
                x, u = X(tr), X(te)
                if train:
                    norm = tr.groupby("mmwr_week")[train].mean()
                    res = tr[train] - tr.mmwr_week.map(norm)
                    sd = res.std(ddof=0)
                    te["anom"] = te[test] - te.mmwr_week.map(norm)
                    x, u = np.c_[x, res / sd], np.c_[u, te.anom / sd]
                mu, b = altfit(
                    x,
                    u,
                    tr.deaths.values,
                    nb if j == 2 else False,
                    trend if j == 2 else True,
                    penalty if j == 2 else 1,
                )
                te[f"m{j}"] = mu / t
                if j == 2:
                    te["expected"] = mu
                    te["annual_coef"] = b[3] if trend else 0
            O.append(te)
    o = pd.concat(O, ignore_index=True)
    for j in range(3):
        for (r, y), z in o.groupby(["region", "mmwr_year"]):
            if y == 2021:
                continue
            earlier = o[(o.region == r) & (o.mmwr_year < y)]
            c = sorted(earlier[f"m{j}"], reverse=True)[3 * (y - 2021)]
            b = z[f"m{j}"] > c
            o.loc[z.index, f"s{j}"] = (b & (b.cumsum() <= 3)).astype(int)

    return o


def replay(o, cap, quota=None, tie=False):
    results = []
    for (r, y), z in o.groupby(["region", "mmwr_year"]):
        if y == 2021:
            continue
        h = o[(o.region == r) & (o.mmwr_year < y) & (o.reach > 0)]
        z = z.copy()

        def ranks(f, x):
            a = np.array(h[f])
            b = np.array(x[f])[:, None]
            return (a < b).sum(1) * 2 + (a == b).sum(1)

        def score(x, j):
            rr = ranks("reach", x)
            extra = ranks(["reach", "anom", "m2"][j], x)
            return 8 * len(h) * x.sev + rr + extra

        for j in range(3):
            q = (y - 2021) * (quota or cap)
            c = sorted(score(h, j), reverse=True)[q]
            s = score(z, j)
            ok = (z.reach > 0) & ((s >= c) if tie else (s > c))
            z[f"a{j}"] = ok & (ok.cumsum() <= cap)
            z[f"tie{j}"] = (z.reach > 0) & (s == c)
            z[f"cut{j}"] = c / (4 * len(h))
            z[f"rank{j}"] = s / (4 * len(h))
            z[f"before{j}"] = (ok.cumsum() - ok.astype(int)).clip(upper=cap)
        z["N"] = len(h)
        results.append(z)
    return pd.concat(results)


def counts(z, idx):
    v = z[z[idx] == 1]
    return [len(v), int(v.start.sum()), int(v.high.sum()), len(v) - int(v.high.sum())]


def mcn(z, i, j):
    u = z[z.start]
    a = sum(u[f"a{i}"] & ~u[f"a{j}"])
    b = sum(u[f"a{j}"] & ~u[f"a{i}"])
    return (a, b, binomtest(a, a + b).pvalue if a + b else 1.0)


def refits():
    frame = pd.read_csv(DATA / "regional_weeks.tsv", sep="\t", float_precision="round_trip")
    if len(frame) != 352 or frame.duplicated(keys).any():
        raise ValueError("Incomplete or duplicate regional records")
    original = evaluate(frame)
    yield "base", original
    for name, args in [
        ("no_trend", dict(trend=False)),
        ("nb", dict(nb=True)),
        ("nb_no_trend", dict(nb=True, trend=False)),
        ("lambda0", dict(penalty=0)),
        ("lambda0.1", dict(penalty=0.1)),
        ("lambda10", dict(penalty=10)),
        ("w92_low", dict(scenario="low")),
        ("w92_high", dict(scenario="high")),
    ]:
        yield name, evaluate(frame, **args)
    for name, method, q in [
        ("inverted_cdf", "inverted_cdf", 0.9),
        ("p95", "higher", 0.95),
    ]:
        other = original.copy()
        for (r, y), g in other.groupby(keys[:2]):
            hist = frame[(frame.region == r) & (frame.mmwr_year <= y - 2)].deaths
            t = np.quantile(hist.fillna(1), q, method=method)
            assert t > 9 and t == np.quantile(hist.fillna(9), q, method=method)
            other.loc[g.index, "th"] = t
            other.loc[g.index, "m2"] = g.expected / t
            other.loc[g.index, "high"], other.loc[g.index, "start"] = flags(g.deaths, t)
        yield name, other


def select_weeks(fit, coverage, window, cap, quota=None, tie=False):
    data = fit.merge(
        coverage, on=["region", "target_week"], validate="one_to_one"
    ).sort_values(keys)
    if len(data) != 220 or data.duplicated(keys).any():
        raise ValueError("Incomplete calendar")
    data["reach"] = data[window] / data.den
    data["sev"] = data["sev" + window]
    u = replay(data, cap, quota, tie)
    warning = (u.sev == 2) & (u.reach > 0)
    u["a3"] = warning & (warning.groupby([u.region, u.mmwr_year]).cumsum() <= cap)
    return u


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    coverage = pd.read_csv(DATA / "coverage.tsv", sep="\t")
    panels = []
    totals = []
    checks = []
    for name, fit in refits():
        settings = [("local", 3, 3, False)]
        if name == "base":
            settings = [
                (win, c, c, False) for win in ["local", "original"] for c in range(1, 7)
            ]
            settings += [
                (win, 3, q, False) for win in ["local", "original"] for q in (4, 5)
            ]
            settings += [
                (win, c, c, True) for win in ["local", "original"] for c in (2, 3)
            ]
            fit.to_csv(out / "predictions.tsv", sep="\t", index=False)
        for (reg, y), g in fit.groupby(keys[:2]):
            checks.append(
                [
                    name,
                    reg,
                    y,
                    g.th.iloc[0],
                    g.high.sum(),
                    g.start.sum(),
                    g.deaths.count(),
                    g.deaths.sum(),
                    g.deaths.fillna(1).sum(),
                    g.deaths.fillna(9).sum(),
                    g.expected.sum(),
                    g.annual_coef.iloc[0],
                ]
            )
        for win, c, q, tie in settings:
            u = select_weeks(fit, coverage, win, c, q, tie)
            if name == "base" and win == "local" and c == q and not tie:
                panels.append(u.assign(cap=c))
            for j, label in enumerate(
                ["reach", "temperature", "mortality", "early_warning"]
            ):
                chosen = f"a{j}"
                n, b, h, l = counts(u, chosen)
                a, d, p = mcn(u, j, 0)
                missed = u.start & ~u[chosen] & (u.reach > 0)
                available = (
                    int((missed & (u[f"before{j}"] < c)).sum()) if j != 3 else None
                )
                totals.append(
                    [
                        name,
                        win,
                        c,
                        q,
                        tie,
                        label,
                        int(u.start.sum()),
                        int(u.high.sum()),
                        n,
                        b,
                        h - b,
                        l,
                        a,
                        d,
                        p,
                        available,
                    ]
                )
    pd.DataFrame(
        checks,
        columns=[
            "model",
            "region",
            "year",
            "threshold",
            "high",
            "starts",
            "visible",
            "subtotal",
            "lower",
            "upper",
            "predicted",
            "trend",
        ],
    ).to_csv(out / "calibration.tsv", sep="\t", index=False)
    pd.DataFrame(
        totals,
        columns=[
            "model",
            "window",
            "cap",
            "target",
            "inclusive",
            "rule",
            "starts",
            "high",
            "selected",
            "captured",
            "continuing",
            "lower",
            "unique",
            "lost",
            "p_vs_reach",
            "miss_with_room",
        ],
    ).to_csv(out / "comparison.tsv", sep="\t", index=False)
    pd.concat(panels).to_csv(out / "decisions.tsv", sep="\t", index=False)
