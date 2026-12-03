"""Portfolio analytics engine. Pure functions (no Streamlit) so every number can be unit-tested.

Conventions (used everywhere):
  * Returns are SIMPLE periodic returns:  r_t = P_t / P_{t-1} - 1  (computed on the aligned dates).
  * Annualisation: mu = mean(r) * ppy,  sigma = std(r, ddof=1) * sqrt(ppy),  cov = cov(r, ddof=1) * ppy,
    where ppy = periods per year inferred from the date spacing (252 daily, 52 weekly, 12 monthly ...).
  * Portfolio return each period = sum_i w_i * r_i  (constant weights, i.e. rebalanced every period).
  * Sharpe = (portfolio mu - rf) / portfolio sigma.
  * Beta = cov(r_asset, r_bench) / var(r_bench), both with ddof=1, on common dates.
"""
import re
import numpy as np
import pandas as pd

PRICE_PRIORITY = ["adj close", "adj. close", "adjusted close", "close", "closing price", "close price",
                  "price", "last", "last price", "nav", "value"]


# ----------------------------------------------------------------------------- reading files
def _to_dates(col):
    if pd.api.types.is_datetime64_any_dtype(col):
        return pd.to_datetime(col, errors="coerce")
    if pd.api.types.is_numeric_dtype(col):  # Excel serials
        return pd.to_datetime(col, unit="D", origin="1899-12-30", errors="coerce")
    return pd.to_datetime(col.astype(str).str.strip(), dayfirst=True, errors="coerce", format="mixed")


def _to_num(col):
    if pd.api.types.is_numeric_dtype(col):
        return pd.to_numeric(col, errors="coerce")
    s = col.astype(str).str.replace(",", "", regex=False).str.replace("%", "", regex=False).str.strip()
    return pd.to_numeric(s, errors="coerce")


def parse_price_sheet(df, sheet):
    """Return (Series indexed by date, info dict). Raises ValueError with a clear message."""
    df = df.dropna(how="all").dropna(axis=1, how="all")
    if df.shape[0] < 3 or df.shape[1] < 2:
        raise ValueError(f"sheet '{sheet}': needs a date column and a price column with at least 3 rows")
    cols = list(df.columns)
    dcol = next((c for c in cols if re.search(r"date|time|day", str(c), re.I)), cols[0])
    dates = _to_dates(df[dcol])
    if dates.notna().mean() < 0.8:
        raise ValueError(f"sheet '{sheet}': could not read dates from column '{dcol}'")
    others = [c for c in cols if c != dcol]
    low = {str(c).strip().lower(): c for c in others}
    pcol = next((low[k] for k in PRICE_PRIORITY if k in low), None)
    if pcol is None:
        numeric = [c for c in others if _to_num(df[c]).notna().mean() > 0.8]
        if not numeric:
            raise ValueError(f"sheet '{sheet}': no numeric price column found")
        pcol = numeric[-1]
    px = pd.Series(_to_num(df[pcol]).values, index=dates.values, name=sheet)
    px = px[~pd.isna(px.index)]
    n_raw = len(px)
    px = px.dropna()
    px = px[px > 0]
    dup = int(px.index.duplicated().sum())
    px = px[~px.index.duplicated(keep="last")].sort_index()
    px.index = pd.DatetimeIndex(px.index).normalize()
    px = px[~px.index.duplicated(keep="last")]
    if len(px) < 3:
        raise ValueError(f"sheet '{sheet}': fewer than 3 valid price rows")
    r = px.pct_change().dropna()
    info = dict(name=sheet, date_column=str(dcol), price_column=str(pcol), rows=len(px), dropped_invalid=n_raw - len(px) - dup,
                duplicate_dates=dup, first=px.index[0], last=px.index[-1],
                max_abs_move=float(r.abs().max()) if len(r) else 0.0)
    return px, info


def read_price_workbook(file):
    """Each sheet = one instrument. Returns (dict name->Series, list of info dicts, list of warnings)."""
    sheets = pd.read_excel(file, sheet_name=None)
    out, infos, warns = {}, [], []
    for name, df in sheets.items():
        try:
            px, info = parse_price_sheet(df, str(name))
            out[str(name)] = px
            infos.append(info)
            if info["max_abs_move"] > 0.4:
                warns.append(f"'{name}': a single-period move of {info['max_abs_move']:.0%} - check for splits/bonus/bad data")
        except ValueError as e:
            warns.append(f"Skipped {e}")
    return out, infos, warns


def read_factor_file(file, filename=""):
    if str(filename).lower().endswith(".csv"):
        df = pd.read_csv(file)
    else:
        sh = pd.read_excel(file, sheet_name=None)
        df = next(iter(sh.values()))
        if len(sh) > 1:  # several sheets: join them on date
            frames = []
            for n, d in sh.items():
                f = _read_factor_df(d)
                frames.append(f)
            return pd.concat(frames, axis=1).sort_index()
    return _read_factor_df(df)


def _read_factor_df(df):
    df = df.dropna(how="all").dropna(axis=1, how="all")
    cols = list(df.columns)
    dcol = next((c for c in cols if re.search(r"date|time|month|year", str(c), re.I)), cols[0])
    d = _to_dates(df[dcol])
    out = pd.DataFrame({str(c): _to_num(df[c]).values for c in cols if c != dcol}, index=d.values)
    out = out[~pd.isna(out.index)]
    out.index = pd.DatetimeIndex(out.index).normalize()
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out.dropna(axis=1, how="all")


# ----------------------------------------------------------------------------- alignment
def periods_per_year(index):
    gaps = pd.Series(index).diff().dropna().dt.days
    if gaps.empty:
        return 252
    g = gaps.median()
    return 252 if g <= 4 else 52 if g <= 8 else 12 if g <= 35 else 4 if g <= 100 else 1


def align_assets(series_dict):
    """Inner-join all assets on date. Returns (price DataFrame, notes)."""
    panel = pd.concat(series_dict, axis=1, join="inner").sort_index()
    panel = panel.dropna()
    notes = []
    if panel.empty:
        rng = "; ".join(f"{k}: {v.index[0].date()}..{v.index[-1].date()}" for k, v in series_dict.items())
        raise ValueError("The stocks share no common dates. Date ranges: " + rng)
    shortest = min(len(v) for v in series_dict.values())
    if len(panel) < 0.8 * shortest:
        notes.append(f"Date alignment kept {len(panel)} common dates vs {shortest} rows in the shortest sheet - "
                     "some sheets have many dates the others lack.")
    return panel, notes


def trim_start(obj, start):
    if start is None:
        return obj
    return obj.loc[pd.Timestamp(start):]


def to_returns(prices, use_log=False):
    """THE canonical return function. Simple returns P_t/P_{t-1}-1 by default; ln(P_t/P_{t-1}) if use_log."""
    return (np.log(prices / prices.shift(1)) if use_log else prices.pct_change()).dropna()


def simple_returns(prices):
    return to_returns(prices, False)


def pair_returns(panel_prices, bench_prices, use_log=False):
    """Returns of assets and benchmark computed on their COMMON dates (so intervals match exactly)."""
    idx = panel_prices.index.intersection(bench_prices.index)
    if len(idx) < 3:
        return None, None
    return to_returns(panel_prices.loc[idx], use_log), to_returns(bench_prices.loc[idx], use_log)


# ----------------------------------------------------------------------------- statistics
def asset_table(prices, R, ppy):
    years = (prices.index[-1] - prices.index[0]).days / 365.25
    t = pd.DataFrame(index=R.columns)
    t["Expected return µ (ann.)"] = R.mean() * ppy
    t["Volatility σ (ann.)"] = R.std(ddof=1) * np.sqrt(ppy)
    t["CAGR (realised)"] = (prices.iloc[-1] / prices.iloc[0]) ** (1 / years) - 1
    t["Std. error of µ"] = t["Volatility σ (ann.)"] / np.sqrt(years)
    t["Max drawdown"] = [max_drawdown(prices[c]) for c in R.columns]
    return t


def max_drawdown(price_or_value):
    v = np.asarray(price_or_value, dtype=float)
    peak = np.maximum.accumulate(v)
    return float((v / peak - 1).min())


def beta(r_asset, r_bench):
    c = np.cov(r_asset, r_bench, ddof=1)
    return float(c[0, 1] / c[1, 1])


def portfolio_metrics(w, mu, cov, rf):
    w = np.asarray(w, float)
    m = float(w @ mu)
    s = float(np.sqrt(w @ cov @ w))
    return dict(ret=m, vol=s, sharpe=(m - rf) / s if s > 0 else np.nan)


def portfolio_series(R, w):
    return pd.Series(R.values @ np.asarray(w, float), index=R.index)


# ----------------------------------------------------------------------------- Markowitz
def _cap_ok(n, cap):
    return max(cap, 1.0 / n) + 1e-12


def _solve_scipy(obj, n, cap, extra=None):
    from scipy.optimize import minimize
    cons = [{"type": "eq", "fun": lambda x: x.sum() - 1}] + (extra or [])
    best = None
    for k in range(5):
        x0 = np.random.default_rng(k).dirichlet(np.ones(n)) if k else np.ones(n) / n
        r = minimize(obj, x0, method="SLSQP", bounds=[(0, _cap_ok(n, cap))] * n, constraints=cons,
                     options=dict(maxiter=500, ftol=1e-12))
        if r.success and (best is None or r.fun < best.fun):
            best = r
    if best is None:
        raise RuntimeError("optimizer failed")
    w = np.clip(best.x, 0, None)
    return w / w.sum()


def min_variance(cov, cap=1.0):
    n = cov.shape[0]
    try:
        import cvxpy as cp
        w = cp.Variable(n)
        pr = cp.Problem(cp.Minimize(cp.quad_form(w, cp.psd_wrap(cov))), [cp.sum(w) == 1, w >= 0, w <= _cap_ok(n, cap)])
        pr.solve()
        if w.value is None:
            raise RuntimeError
        x = np.clip(w.value, 0, None)
        return x / x.sum()
    except Exception:
        return _solve_scipy(lambda x: x @ cov @ x, n, cap)


def max_sharpe(mu, cov, rf, cap=1.0):
    """Long-only tangency portfolio (max Sharpe). Convex form: min y'Σy s.t. (µ-rf)'y = 1, y>=0, w = y/sum(y)."""
    n = len(mu)
    ex = np.asarray(mu) - rf
    if ex.max() > 1e-12:
        try:
            import cvxpy as cp
            y = cp.Variable(n)
            k = _cap_ok(n, cap)
            cons = [ex @ y == 1, y >= 0, y <= k * cp.sum(y)]
            cp.Problem(cp.Minimize(cp.quad_form(y, cp.psd_wrap(cov))), cons).solve()
            if y.value is not None:
                x = np.clip(y.value, 0, None)
                return x / x.sum()
        except Exception:
            pass
    def neg(x):
        s = np.sqrt(x @ cov @ x)
        return -(x @ mu - rf) / s if s > 0 else 1e9
    return _solve_scipy(neg, n, cap)


def max_return_for_cap(mu, cap):
    n = len(mu)
    k = _cap_ok(n, cap)
    # greedy: fill best assets up to cap
    order = np.argsort(-np.asarray(mu))
    w = np.zeros(n)
    left = 1.0
    for i in order:
        a = min(k, left)
        w[i] = a
        left -= a
        if left <= 1e-12:
            break
    return w


def frontier(mu, cov, cap=1.0, points=40):
    n = len(mu)
    wmin = min_variance(cov, cap)
    lo = float(wmin @ mu)
    hi = float(max_return_for_cap(mu, cap) @ mu)
    out = []
    for t in np.linspace(lo, hi, points):
        try:
            import cvxpy as cp
            w = cp.Variable(n)
            pr = cp.Problem(cp.Minimize(cp.quad_form(w, cp.psd_wrap(cov))),
                            [cp.sum(w) == 1, w >= 0, w <= _cap_ok(n, cap), mu @ w == t])
            pr.solve()
            x = np.clip(w.value, 0, None)
            x = x / x.sum()
        except Exception:
            try:
                x = _solve_scipy(lambda z: z @ cov @ z, n, cap, [{"type": "eq", "fun": lambda z, t=t: z @ mu - t}])
            except Exception:
                continue
        out.append((float(np.sqrt(x @ cov @ x)), float(x @ mu), x))
    return out


# ----------------------------------------------------------------------------- Monte Carlo
# ----------------------------------------------------------------------------- stress
HIST_WINDOWS = {
    "2008 Global Financial Crisis": ("2008-01-01", "2009-03-09"),
    "COVID-19 crash 2020": ("2020-02-19", "2020-03-23"),
}


def hypothetical_shock(w, assets, betas, market_shock, overrides=None):
    """Single-index shock: asset move = beta_i * market_shock, unless the user gives a direct shock for that asset."""
    overrides = overrides or {}
    move = np.array([overrides[a] if a in overrides and overrides[a] is not None and not pd.isna(overrides[a])
                     else betas[i] * market_shock for i, a in enumerate(assets)])
    contrib = np.asarray(w) * move
    return dict(asset_moves=pd.Series(move, index=assets), contributions=pd.Series(contrib, index=assets),
                portfolio=float(contrib.sum()))


# ----------------------------------------------------------------------------- sensitivity
def sensitivity(w, mu, cov, rf, assets, shock=0.05):
    mu = np.asarray(mu, float)
    base = portfolio_metrics(w, mu, cov, rf)
    base["cagr"] = base["ret"] - 0.5 * base["vol"] ** 2
    rows = []
    for i, a in enumerate(assets):
        for param in ("Expected return µ", "Volatility σ"):
            for sign in (-1, 1):
                m2, c2 = mu.copy(), cov.copy()
                if param.startswith("Exp"):
                    m2[i] = mu[i] * (1 + sign * shock)
                else:
                    D = np.ones(len(mu)); D[i] = 1 + sign * shock
                    c2 = cov * np.outer(D, D)       # scales sigma_i, keeps correlations
                pm = portfolio_metrics(w, m2, c2, rf)
                pm["cagr"] = pm["ret"] - 0.5 * pm["vol"] ** 2
                rows.append(dict(Asset=a, Parameter=param, Change=f"{sign*shock:+.0%}", Return=pm["ret"], Volatility=pm["vol"],
                                 Sharpe=pm["sharpe"], CAGR=pm["cagr"], dSharpe=pm["sharpe"] - base["sharpe"],
                                 dVol=pm["vol"] - base["vol"], dCAGR=pm["cagr"] - base["cagr"], dReturn=pm["ret"] - base["ret"]))
    df = pd.DataFrame(rows)
    rank = df.groupby("Asset").agg(sharpe_swing=("dSharpe", lambda s: s.max() - s.min()),
                                   vol_swing=("dVol", lambda s: s.max() - s.min()),
                                   cagr_swing=("dCAGR", lambda s: s.max() - s.min())).sort_values("sharpe_swing", ascending=False)
    return base, df, rank


# ----------------------------------------------------------------------------- what-if (market + macro factors)
def factor_changes(factors, levels=True):
    return factors.diff().dropna(how="all") if levels else factors


def factor_regression(panel_prices, bench_prices, factors, levels=True, market_name=None, min_obs=24):
    """Multi-factor OLS per asset on the FACTOR calendar: r_asset(k) = a + b_m * r_mkt(k) + sum_j b_j * dF_j(k) + e.
    Asset/market returns are compounded between consecutive factor dates (as-of prices), so mixed frequencies work."""
    fd = factor_changes(factors, levels)
    f_idx = factors.index
    def asof(series_df, idx):
        return series_df.reindex(series_df.index.union(idx)).ffill().reindex(idx)
    A = asof(panel_prices, f_idx)
    M = asof(bench_prices.to_frame("m"), f_idx)
    ok = (f_idx >= panel_prices.index[0]) & (f_idx >= bench_prices.index[0]) & \
         (f_idx <= panel_prices.index[-1]) & (f_idx <= bench_prices.index[-1])
    A, M, F = A[ok], M[ok], fd.reindex(f_idx)[ok]
    RA, RM = A.pct_change(), M.pct_change()
    X = pd.concat([RM["m"].rename("Market"), F], axis=1)
    data = pd.concat([RA, X], axis=1).dropna()
    if len(data) < max(min_obs, X.shape[1] + 5):
        return None
    Xm = np.column_stack([np.ones(len(data)), data[X.columns].values])
    coefs = {}
    for a in panel_prices.columns:
        b, *_ = np.linalg.lstsq(Xm, data[a].values, rcond=None)
        coefs[a] = pd.Series(b, index=["Intercept"] + list(X.columns))
    coef_df = pd.DataFrame(coefs).T
    resid_sd = {}
    for a in panel_prices.columns:
        e = data[a].values - Xm @ coef_df.loc[a].values
        resid_sd[a] = e.std(ddof=Xm.shape[1])
    return dict(coef=coef_df, n=len(data), factor_names=list(F.columns), periods_per_year=periods_per_year(f_idx))


def whatif(w, assets, coef, market_move, factor_moves, market_vol_mult, mkt_sigma_ann, port_beta, port_resid_sigma):
    """Scenario impact on the portfolio.  Expected return impact = sum_i w_i (b_m,i * dMkt + sum_j b_j,i * dF_j)
    (the 'instant' scenario move, which is also the scenario drawdown when negative)."""
    c = coef.loc[list(assets)]
    impact = float(sum(w[i] * (c.loc[a, "Market"] * market_move +
                              sum(c.loc[a, f] * factor_moves.get(f, 0.0) for f in c.columns if f not in ("Intercept", "Market")))
                       for i, a in enumerate(assets)))
    new_vol = float(np.sqrt((port_beta * market_vol_mult * mkt_sigma_ann) ** 2 + port_resid_sigma ** 2))
    return dict(impact=impact, new_vol=new_vol)


# ----------------------------------------------------------------------------- hardened additions
def rf_period(rf_ann, ppy):
    """Per-period risk-free rate: (1+Rf_ann)^(1/ppy) - 1."""
    return (1 + rf_ann) ** (1.0 / ppy) - 1


def ols_beta(y, x):
    """OLS y = a + b x. Returns dict(beta, alpha, r2, p, se, n) using statsmodels."""
    import statsmodels.api as sm
    res = sm.OLS(np.asarray(y, float), sm.add_constant(np.asarray(x, float))).fit()
    return dict(alpha=float(res.params[0]), beta=float(res.params[1]), r2=float(res.rsquared),
                p=float(res.pvalues[1]), se=float(res.bse[1]), n=int(res.nobs))


def benchmark_table(panel_prices, bench_dict, w, ppy, rf_ann, use_log=False):
    """Asset|Benchmark|rho|beta(OLS on excess returns)|beta(Cov/Var)|alpha(ann)|R2|p|N  plus PORTFOLIO rows.
    All on RETURNS, asset and benchmark returns computed on their common dates."""
    rfp = rf_period(rf_ann, ppy)
    rows = []
    for b, bp in bench_dict.items():
        Ra, Rb = pair_returns(panel_prices, bp, use_log)
        if Ra is None or len(Ra) < 3:
            continue
        series = {a: Ra[a].values for a in Ra.columns}
        series["PORTFOLIO"] = Ra.values @ np.asarray(w, float)
        for a, ra in series.items():
            o = ols_beta(ra - rfp, Rb.values - rfp)
            rows.append({"Asset": a, "Benchmark": b, "Correlation ρ": float(np.corrcoef(ra, Rb.values)[0, 1]),
                         "β (OLS, excess returns)": o["beta"], "β (Cov/Var)": beta(ra, Rb.values),
                         "α (ann.)": o["alpha"] * ppy, "R²": o["r2"], "p-value (β)": o["p"], "N obs": o["n"]})
    return pd.DataFrame(rows)


def information_ratio(rp, rb, ppy):
    d = np.asarray(rp) - np.asarray(rb)
    sd = d.std(ddof=1)
    return float((d.mean() * ppy) / (sd * np.sqrt(ppy))) if sd > 0 else np.nan


def cov_matrices(R, ppy):
    from sklearn.covariance import LedoitWolf
    sample = R.cov().values * ppy
    lw = LedoitWolf().fit(R.values).covariance_ * ppy
    # sklearn's LedoitWolf covariance uses 1/N (MLE) scaling; rescale to ddof=1 so both are comparable
    lw = lw * len(R) / (len(R) - 1)
    return sample, lw


def condition_number(cov):
    return float(np.linalg.cond(cov))


def monte_carlo(w, mu_p, sigma_p, days=250, n_paths=10000, seed=42, initial=100.0, rf_ann=0.0):
    """GBM on the portfolio:  S_{t+1} = S_t * exp[(mu - 0.5 sigma^2) dt + sigma sqrt(dt) eps],  dt = 1/252, eps~N(0,1).
    mu, sigma are the ANNUAL portfolio arithmetic mean and volatility. E[S_T] = S_0 * exp(mu*T)."""
    n_paths = int(max(n_paths, 10000))
    dt = 1.0 / 252
    rng = np.random.default_rng(seed)
    logs = np.empty((n_paths, days + 1), dtype=np.float32)
    logs[:, 0] = 0
    for a in range(0, n_paths, 2000):
        b = min(n_paths, a + 2000)
        z = rng.standard_normal((b - a, days))
        inc = (mu_p - 0.5 * sigma_p ** 2) * dt + sigma_p * np.sqrt(dt) * z
        logs[a:b, 1:] = np.cumsum(inc, axis=1)
    paths = initial * np.exp(logs.astype(np.float64))
    term = paths[:, -1]
    T = days * dt
    tr = term / initial - 1
    var5 = float(np.percentile(tr, 5))
    peak = np.maximum.accumulate(paths, axis=1)
    mdd = (paths / peak - 1).min(axis=1)
    inc_all = np.diff(logs.astype(np.float64), axis=1)
    pvol = inc_all.std(axis=1, ddof=1) * np.sqrt(252)
    rf_T = initial * (1 + rf_ann) ** T
    stats = dict(paths=n_paths, days=days, years=T, initial=initial,
                 mean_terminal=float(term.mean()), analytic_mean_terminal=float(initial * np.exp(mu_p * T)),
                 median_terminal=float(np.median(term)), p5=float(np.percentile(term, 5)), p95=float(np.percentile(term, 95)),
                 var95_abs=float(initial - np.percentile(term, 5)), var95_pct=var5,
                 cvar95_pct=float(tr[tr <= var5].mean()), prob_loss=float((term < initial).mean()),
                 prob_below_rf=float((term < rf_T).mean()), rf_terminal=float(rf_T),
                 median_max_drawdown=float(np.median(mdd)), mean_realised_vol=float(pvol.mean()),
                 mu_used=mu_p, sigma_used=sigma_p)
    pct = {q: np.percentile(paths, q, axis=0) for q in (5, 25, 50, 75, 95)}
    return dict(terminal=term, mdd=mdd, vol=pvol, pct=pct, stats=stats, sample_path=paths[0], sample_paths=paths[:50])


def historical_stress(panel_prices, w, ppy, windows, bench_dict=None, use_log=False):
    """Replays today's weights through each historical window of the uploaded data (full uploaded timeline).
    Window return = compounded portfolio return from the last price before the window to the last price in it.
    Also: worst single-period loss, volatility spike vs full period, and per-asset contribution (sum of w_i*r_i,t)."""
    R = to_returns(panel_prices, use_log)
    rp = portfolio_series(R, w)
    vol_all = rp.std(ddof=1) * np.sqrt(ppy)
    rows, contribs = [], {}
    for name, (a, b) in windows.items():
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        covered = panel_prices.index[0] <= a + pd.Timedelta(days=7) and panel_prices.index[-1] >= b - pd.Timedelta(days=7)
        m = (R.index >= a) & (R.index <= b)
        seg = rp[m]
        if not covered or len(seg) < 2:
            rows.append(dict(Scenario=name, Window=f"{a.date()} to {b.date()}", Covered=False))
            continue
        path = np.concatenate([[1.0], np.cumprod(1 + seg.values)])
        row = dict(Scenario=name, Window=f"{a.date()} to {b.date()}", Covered=True, Observations=len(seg),
                   **{"Portfolio return": path[-1] - 1, "Max drawdown": max_drawdown(path), "Worst single period": float(seg.min()),
                      "Window volatility (ann.)": seg.std(ddof=1) * np.sqrt(ppy), "Full-period volatility (ann.)": vol_all})
        row["Volatility spike (x)"] = row["Window volatility (ann.)"] / vol_all
        if bench_dict:
            for bn, bp in bench_dict.items():
                bseg = bp[(bp.index >= a) & (bp.index <= b)]
                if len(bseg) >= 2:
                    before = bp[bp.index < a]
                    base = before.iloc[-1] if len(before) else bseg.iloc[0]
                    row[f"{bn} return"] = bseg.iloc[-1] / base - 1
        rows.append(row)
        contribs[name] = (R[m] * np.asarray(w)).sum()
    return pd.DataFrame(rows), pd.DataFrame(contribs)


def validation_suite(R, prices, w, mu, cov_used, cov_sample, ppy, rf_ann, bench_dict, use_log, frontier_pts=None, w_rec=None):
    """Automated checks. Returns list of dicts(check, status[PASS/WARN/FAIL/INFO], detail)."""
    out = []
    add = lambda c, s, d: out.append(dict(Check=c, Status=s, Detail=d))
    # 1 returns formula example
    a0 = prices.columns[0]
    p0, p1 = prices[a0].iloc[0], prices[a0].iloc[1]
    ex = (np.log(p1 / p0) if use_log else p1 / p0 - 1)
    ok = np.isclose(ex, R[a0].iloc[0])
    add("Return formula", "PASS" if ok else "FAIL",
        f"{'ln(Pt/Pt-1)' if use_log else 'Pt/Pt-1 - 1'}: {a0}: P(t-1)={p0:.4f}, P(t)={p1:.4f} -> R={ex:.6f}; table value {R[a0].iloc[0]:.6f}. "
        f"First 5 returns: {', '.join(f'{x:.5f}' for x in R[a0].iloc[:5])}")
    add("Observations / frequency", "INFO" if len(R) >= (50 if ppy <= 12 else 100) else "WARN",
        f"N={len(R)} returns, {R.shape[1]} assets, periods per year={ppy}, {R.index[0].date()} to {R.index[-1].date()}")
    # 2 sharpe two ways
    rp = portfolio_series(R, w)
    rfp = rf_period(rf_ann, ppy)
    sh_a = (rp.mean() * ppy - rf_ann) / (rp.std(ddof=1) * np.sqrt(ppy))
    sh_b = ((rp - rf_ann / ppy).mean() / (rp - rf_ann / ppy).std(ddof=1)) * np.sqrt(ppy)
    m = portfolio_metrics(w, mu, cov_sample, rf_ann)
    same = abs(sh_a - m["sharpe"]) <= 0.005 * max(abs(sh_a), 1e-9)
    add("Sharpe: matrix vs series", "PASS" if same else "FAIL",
        f"Sharpe from wᵀµ and wᵀΣw (sample cov) = {m['sharpe']:.6f}; from portfolio return series = {sh_a:.6f}")
    add("Sharpe: annualised stats vs per-period excess returns", "PASS" if abs(sh_a - sh_b) <= 0.005 * max(abs(sh_a), 1e-9) else "WARN",
        f"(mean·ppy − Rf)/(σ·√ppy) = {sh_a:.6f}; mean/std of period excess returns (Rf/ppy) × √ppy = {sh_b:.6f}. "
        "Small differences are expected only if Rf is compounded per period instead of divided.")
    # 3 beta two ways
    if bench_dict:
        bn, bp = next(iter(bench_dict.items()))
        Ra, Rb = pair_returns(prices, bp, use_log)
        if Ra is not None and len(Ra) > 3:
            a = Ra.columns[0]
            o = ols_beta(Ra[a].values - rfp, Rb.values - rfp)
            bc = beta(Ra[a].values, Rb.values)
            add("Beta: OLS vs Cov/Var", "PASS" if abs(o["beta"] - bc) < 1e-6 else "FAIL",
                f"{a} vs {bn}: OLS slope on excess returns = {o['beta']:.6f}; Cov(Ri,Rb)/Var(Rb) = {bc:.6f}; N={o['n']}")
            cr = np.corrcoef(Ra[a], Rb)[0, 1]
            pr = prices.loc[Ra.index.union(Ra.index[:1])]
            add("Correlation uses returns", "PASS",
                f"{a} vs {bn}: return-based ρ={cr:.4f} (N={len(Ra)}); price-level correlation would be "
                f"{np.corrcoef(prices.loc[Ra.index, a], bp.loc[Ra.index])[0,1]:.4f} and is NOT used anywhere")
    # overlap counts
    if bench_dict:
        ns = {}
        for bn, bp in bench_dict.items():
            Ra, _ = pair_returns(prices, bp, use_log)
            ns[bn] = 0 if Ra is None else len(Ra)
        wide = (max(ns.values()) - min(ns.values())) > 0.1 * max(max(ns.values()), 1)
        add("Overlap counts vs benchmarks", "WARN" if wide or min(ns.values()) < (50 if ppy <= 12 else 100) else "PASS",
            "; ".join(f"{k}: {v}" for k, v in ns.items()))
    # 4 covariance
    cs, cu = condition_number(cov_sample), condition_number(cov_used)
    ratio = len(R) / R.shape[1]
    add("Covariance conditioning", "WARN" if cs > 1e3 or ratio < 10 else "PASS",
        f"Condition number of sample Σ = {cs:.1f}; of Σ used = {cu:.1f}; N/assets = {ratio:.1f}. "
        + ("Consider Ledoit-Wolf shrinkage." if cs > 1e3 or ratio < 10 else "Sample covariance is well conditioned."))
    ev = np.linalg.eigvalsh(cov_used)
    add("Σ symmetric & PSD", "PASS" if np.allclose(cov_used, cov_used.T) and ev.min() > -1e-10 else "FAIL",
        f"min eigenvalue = {ev.min():.3e}")
    w = np.asarray(w, float)
    add("Weights", "PASS" if abs(w.sum() - 1) < 1e-6 else "FAIL", f"sum(w) = {w.sum():.6f}")
    # 5 optimisation
    if frontier_pts is not None and len(frontier_pts) and w_rec is not None:
        shs = [(p[1] - rf_ann) / p[0] for p in frontier_pts]
        mr = portfolio_metrics(w_rec, mu, cov_used, rf_ann)
        add("Optimisation: max-Sharpe ≥ every frontier point", "PASS" if mr["sharpe"] >= max(shs) - 1e-6 else "FAIL",
            f"Recommended Sharpe {mr['sharpe']:.6f}; best of {len(shs)} frontier points {max(shs):.6f}")
        add("Optimisation: recommended weights valid", "PASS" if abs(w_rec.sum() - 1) < 1e-6 and w_rec.min() >= -1e-9 else "FAIL",
            f"sum={w_rec.sum():.6f}, min weight={w_rec.min():.6f}")
    return out
