"""Portfolio Analysis App (Streamlit).  Run:  streamlit run app.py
All numbers come from analytics.py (unit-tested). Every analysis uses ONLY data you fetched/uploaded - no demo data."""
import datetime as dt
import io
import json
import zipfile
import os
import tempfile

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import analytics as A
import datafetch as DF
import storage as DB
import export as EX

st.set_page_config(page_title="Portfolio Analysis", layout="wide")
ss = st.session_state
CLOUD = os.environ.get("PORTFOLIO_CLOUD") == "1" or os.path.exists("/mount/src")
if CLOUD:
    # Public deployment: every visitor gets a private, temporary database (nobody sees anyone else's data).
    if "db_path" not in ss:
        import uuid
        ss["db_path"] = os.path.join(tempfile.gettempdir(), f"portfolio_{uuid.uuid4().hex}.db")
    DB.set_path(ss["db_path"])
for k, v in dict(proc=None, w_user=None, res={}, audit=[], step="1. Data & settings", rec_cache=None).items():
    ss.setdefault(k, v)

STEPS = ["1. Data & settings", "2. Returns & metrics", "3. Correlation & beta", "4. Portfolio & Markowitz",
         "5. Monte Carlo", "6. Stress tests", "7. Sensitivity", "8. What-if scenarios", "9. Export & stored data", "10. Diagnostics"]
PCT = lambda x: f"{x:.2%}"


def fmt_df(df, pct_cols=(), num=3):
    d = df.copy()
    sty = d.style.format({c: "{:.2%}" for c in pct_cols if c in d.columns}, na_rep="-")
    return sty


def audit(msg, level="Info"):
    ss.audit.append(f"[{level}] {msg}")


# ============================================================================ sidebar stepper
st.sidebar.title("Portfolio Analysis")
done = ss.proc is not None
if ss.get("goto"):
    ss["nav"] = ss.pop("goto")
step = st.sidebar.radio("Steps", STEPS, key="nav")
ss.step = step
if done:
    p = ss.proc
    st.sidebar.success(f"Data processed: {len(p['assets'])} stocks, {len(p['bench'])} benchmarks, {p['n']} returns "
                       f"({p['R'].index[0].date()} to {p['R'].index[-1].date()}), {p['ppy']} periods/year, "
                       f"{'log' if p['use_log'] else 'simple'} returns, Rf {p['rf']:.2%}")
else:
    st.sidebar.info("Steps 2-10 stay locked until you complete step 1 and press **Process Data / Run Analysis**.")


def need_data():
    if ss.proc is None:
        st.warning("Please complete step 1 first (Process Data / Run Analysis).")
        st.stop()
    return ss.proc


def ref_benchmark(p, key="ref_bench"):
    names = list(p["bench"])
    return st.sidebar.selectbox("Reference benchmark (for beta etc.)", names, key=key) if step != STEPS[0] else names[0]


def current_weights(p):
    """Weights the user has set (never overwritten except by the explicit Apply button)."""
    a = p["assets"]
    if ss.w_user is None or list(ss.w_user.keys()) != list(a):
        ss.w_user = {x: 100.0 / len(a) for x in a}
    return ss.w_user


def weight_vector(p, label_key):
    """Which weights an analysis uses: user-specified (default) or the recommended ones, always labelled."""
    w_user = np.array([current_weights(p)[a] for a in p["assets"]]) / 100.0
    if abs(w_user.sum() - 1) > 1e-4:
        st.error(f"Your weights sum to {w_user.sum():.2%}, not 100%. Fix them in step 4.")
        st.stop()
    rec = ss.get("w_rec")
    opts = ["User-specified weights"] + (["Recommended (MPT) weights"] if rec is not None and len(rec) == len(w_user) else [])
    c = st.radio("Weights used in this step", opts, key=label_key, horizontal=True)
    return (np.array(rec) if c.startswith("Rec") else w_user), c


def cov_used(p):
    method = ss.get("cov_method", p["cov_default"])
    return (p["cov_lw"] if method.startswith("Ledoit") else p["cov_sample"]), method


@st.cache_data(show_spinner=False)
def cached_frontier(mu, cov, cap, points):
    pts = A.frontier(np.array(mu), np.array(cov), cap, points)
    return [(s, r, list(x)) for s, r, x in pts]


@st.cache_data(show_spinner=False)
def cached_bench_table(prices_json, bench_json, w, ppy, rf, use_log):
    prices = pd.read_json(io.StringIO(prices_json), convert_dates=True)
    bench = {k: pd.read_json(io.StringIO(v), typ="series") for k, v in json.loads(bench_json).items()}
    return A.benchmark_table(prices, bench, np.array(w), ppy, rf, use_log)


def bench_table(p, w):
    return A.benchmark_table(p["prices"], p["bench"], np.asarray(w), p["ppy"], p["rf"], p["use_log"])


def heat(df, title, height=450):
    z = df.values.astype(float)
    fig = go.Figure(go.Heatmap(z=z, x=list(df.columns), y=list(df.index), zmin=-1, zmax=1, colorscale="RdBu_r",
                               text=np.round(z, 2), texttemplate="%{text}", hovertemplate="%{y} / %{x}: %{z:.3f}<extra></extra>"))
    fig.update_layout(title=title, height=height, yaxis_autorange="reversed")
    return fig


# ============================================================================ STEP 1
if step == STEPS[0]:
    st.header("Step 1: Data & settings")
    st.caption("Only data you fetch or upload here is ever analysed. Everything is saved in a local SQLite database "
               "(portfolio_data/portfolio.db), and new data is merged into what is already stored.")
    if CLOUD:
        st.warning("**Online version:** your data lives only in this browser session (private to you, nobody else can see it). "
                   "It disappears when you close the tab or the app restarts. Use **Save my data** (step 9) to download a backup and "
                   "**Restore backup** below to load it back next time, so the app keeps building on your history.")
        bk = st.file_uploader("Restore a backup (.db file from 'Save my data')", type=["db"], key="restore")
        if bk is not None and ss.get("restored") != (bk.name, bk.size):
            try:
                n_ = DB.restore_bytes(bk.getvalue()); ss["restored"] = (bk.name, bk.size)
                st.success(f"Backup restored ({n_:,} price rows merged).")
            except Exception as e:
                st.error(f"Could not restore: {e}")
    mode = st.radio("How do you want to add data?", ["Auto: type NSE tickers (real market data)", "Upload Excel files"], horizontal=True)
    if mode.startswith("Auto"):
        c1, c2 = st.columns(2)
        txt = c1.text_area("Stocks (NSE symbols, comma or line separated)", placeholder="RELIANCE, HDFCBANK, INFY, TCS",
                           help="Bare symbols get '.NS' added. You can also type a full Yahoo symbol like AAPL or 500325.BO.")
        idx_pick = c2.multiselect("Benchmark indices", list(DF.INDEX_MAP), default=["Nifty 50", "Sensex"])
        extra_idx = c2.text_input("Extra benchmark symbols (optional, Yahoo format e.g. ^NSEI)")
        start_f = st.date_input("Fetch history from", dt.date(2015, 1, 1), min_value=dt.date(1996, 1, 1),
                                help="Fetch earlier (e.g. 2007) if you want the 2008 crash available for stress testing.")
        if st.button("Fetch real prices & store", type="primary"):
            with st.spinner("Downloading from Yahoo Finance..."):
                stocks = {t.replace(".NS", ""): t for t in DF.parse_tickers(txt)}
                ok_s, bad_s = DF.fetch_prices(stocks, start_f)
                bm = {n: DF.INDEX_MAP[n] for n in idx_pick}
                bm.update({t.strip(): t.strip() for t in extra_idx.split(',') if t.strip()})
                ok_b, bad_b = DF.fetch_prices(bm, start_f)
            if ok_s: st.success("Stocks stored: " + str({k: f"+{v[0]} new, {v[1]} revised rows" for k, v in DB.save_prices("stock", ok_s, "yfinance").items()}))
            if ok_b: st.success("Benchmarks stored: " + str({k: f"+{v[0]} new, {v[1]} revised rows" for k, v in DB.save_prices("benchmark", ok_b, "yfinance").items()}))
            for k, v in {**bad_s, **bad_b}.items(): st.error(f"{k}: {v}")
            audit(f"Fetched {len(ok_s)} stocks and {len(ok_b)} benchmarks from Yahoo Finance (split/dividend-adjusted closes).")
    else:
        c1, c2, c3 = st.columns(3)
        f1 = c1.file_uploader("File 1: stock prices (one sheet per stock)", type=["xlsx", "xls"], key="f1")
        f2 = c2.file_uploader("File 2: benchmarks (one sheet per benchmark)", type=["xlsx", "xls"], key="f2")
        f3 = c3.file_uploader("File 3 (optional): macro factors", type=["xlsx", "xls", "csv"], key="f3")
        st.caption("Each sheet needs a Date column and a Close/Price column (names are detected; the detected columns are shown below).")
        if st.button("Read files & store", type="primary"):
            for f, kind in ((f1, "stock"), (f2, "benchmark")):
                if f is not None:
                    d, infos, warns = A.read_price_workbook(f)
                    for w_ in warns: st.warning(w_)
                    if d:
                        res = DB.save_prices(kind, d, f"upload:{f.name}")
                        st.success(f"{kind.title()}s stored from {f.name}: " + str({k: f"+{v[0]} new, {v[1]} revised" for k, v in res.items()}))
                        st.dataframe(pd.DataFrame(infos)[["name", "date_column", "price_column", "rows", "first", "last", "duplicate_dates", "dropped_invalid"]],
                                     hide_index=True)
                        audit(f"Read {len(d)} {kind} sheet(s) from {f.name}.")
            if f3 is not None:
                try:
                    fac = A.read_factor_file(f3, f3.name)
                    DB.save_factors(fac)
                    st.success(f"Factors stored: {list(fac.columns)}")
                except Exception as e:
                    st.error(f"Could not read factor file: {e}")

    st.divider()
    st.subheader("Choose what to analyse")
    stock_tbl, bench_tbl = DB.list_names("stock"), DB.list_names("benchmark")
    if stock_tbl.empty or bench_tbl.empty:
        st.info("Add at least 2 stocks and 1 benchmark above. Stored so far: "
                f"{len(stock_tbl)} stocks, {len(bench_tbl)} benchmarks.")
    else:
        c1, c2 = st.columns(2)
        c1.dataframe(stock_tbl, hide_index=True); c2.dataframe(bench_tbl, hide_index=True)
        sel_s = c1.multiselect("Stocks in portfolio", list(stock_tbl.name), default=list(stock_tbl.name))
        sel_b = c2.multiselect("Benchmarks", list(bench_tbl.name), default=list(bench_tbl.name))
        fac_all = DB.load_factors()
        sel_f = []
        if fac_all is not None:
            sel_f = st.multiselect("Macro factors (optional)", list(fac_all.columns), default=list(fac_all.columns))
        c1, c2, c3 = st.columns(3)
        rf_pct = c1.number_input("Risk-free rate, % per year (required)", value=None, min_value=0.0, max_value=50.0, step=0.1,
                                 placeholder="e.g. 7.0", help="Used for Sharpe, betas and Monte Carlo. There is no default: enter your own number "
                                 "(for example the current 91-day T-bill or 10-year G-Sec yield).")
        ret_type = c2.radio("Return type", ["Simple returns (standard)", "Log returns"], help="Simple returns are used by default.")
        c3.markdown("**Analysis start date**")
        start_mode = c3.radio("From which date should the analysis start?",
                              ["From 1 Jan 2015 (default)", "Full uploaded history", "Custom date"], label_visibility="collapsed")
        custom = c3.date_input("Custom start", dt.date(2015, 1, 1), disabled=start_mode != "Custom date")
        factor_levels = True
        if sel_f:
            factor_levels = st.radio("Macro factor values are", ["Levels (e.g. repo rate 6.5 -> use changes)", "Already changes"], horizontal=True).startswith("Levels")
        if rf_pct is None:
            st.error("Enter the risk-free rate to continue. The app never assumes 0%.")
        if st.button("Process Data / Run Analysis", type="primary", disabled=rf_pct is None or len(sel_s) < 2 or len(sel_b) < 1):
            try:
                with st.spinner("Processing..."):
                    ss.audit = []
                    stocks = DB.load_prices("stock", sel_s); benches = DB.load_prices("benchmark", sel_b)
                    full, notes = A.align_assets(stocks)
                    for n_ in notes: st.warning(n_); audit(n_, "Warn")
                    start = {"From 1 Jan 2015 (default)": pd.Timestamp("2015-01-01"), "Full uploaded history": None,
                             "Custom date": pd.Timestamp(custom)}[start_mode]
                    if start is not None and start > full.index[-1] - pd.Timedelta(days=60):
                        raise ValueError(f"Start date {start.date()} leaves less than 60 days of data (data ends {full.index[-1].date()}).")
                    prices = A.trim_start(full, start)
                    bench = {k: A.trim_start(v, start) for k, v in benches.items()}
                    use_log = ret_type.startswith("Log")
                    R = A.to_returns(prices, use_log)
                    ppy = A.periods_per_year(prices.index)
                    if len(R) < 30:
                        raise ValueError(f"Only {len(R)} return observations after alignment/trim - need at least 30.")
                    s_cov, lw_cov = A.cov_matrices(R, ppy)
                    cn = A.condition_number(s_cov)
                    cov_default = "Ledoit-Wolf shrinkage" if (cn > 1e3 or len(R) < 10 * R.shape[1]) else "Sample covariance"
                    fac = None
                    if sel_f:
                        fac = fac_all[sel_f]
                    ss.proc = dict(assets=list(prices.columns), prices=prices, full=full, bench=bench, bench_full=benches, R=R, n=len(R), ppy=ppy,
                                   rf=rf_pct / 100.0, use_log=use_log, mu=R.mean().values * ppy, cov_sample=s_cov, cov_lw=lw_cov,
                                   cov_default=cov_default, factors=fac, factor_levels=factor_levels, start=start,
                                   start_label=start_mode)
                    ss.res = {}; ss.pop("w_rec", None); ss.w_user = None
                    ss["cov_method"] = cov_default
                    audit(f"Aligned {len(stocks)} stocks on {len(full)} common dates ({full.index[0].date()} to {full.index[-1].date()}); "
                          f"analysis window {prices.index[0].date()} to {prices.index[-1].date()} ({len(R)} returns).")
                    audit(f"Frequency detected from median date spacing: {ppy} periods per year.")
                    audit(f"Return formula: {'ln(Pt/Pt-1)' if use_log else 'Pt/Pt-1 - 1'}.")
                    audit(f"Covariance used by default: {cov_default} (condition number of sample covariance {cn:,.1f}, N/assets {len(R)/R.shape[1]:.1f}).")
                    est = {}
                    t_ = A.asset_table(prices, R, ppy)
                    bt = A.benchmark_table(prices, bench, np.ones(len(prices.columns)) / len(prices.columns), ppy, rf_pct / 100.0, use_log)
                    for a in prices.columns:
                        row = bt[(bt.Asset == a)].iloc[0] if len(bt) else None
                        est[a] = dict(mu=float(t_.loc[a, "Expected return µ (ann.)"]), sigma=float(t_.loc[a, "Volatility σ (ann.)"]),
                                      beta=None if row is None else float(row["β (OLS, excess returns)"]), se_mu=float(t_.loc[a, "Std. error of µ"]))
                    DB.save_run(dict(rf=rf_pct, start=str(start), use_log=use_log, assets=list(prices.columns), benchmarks=list(bench)),
                                len(R), ppy, prices.index[0].date(), prices.index[-1].date(), est)
                st.success("Data processed. Open step 2 in the sidebar.")
                ss["goto"] = STEPS[1]
                st.rerun()
            except Exception as e:
                st.error(f"Could not process: {e}")

# ============================================================================ STEP 2
elif step == STEPS[1]:
    p = need_data()
    st.header("Step 2: Returns & annualised metrics")
    R, prices, ppy = p["R"], p["prices"], p["ppy"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Return observations (N)", p["n"]); c2.metric("Periods per year", ppy)
    c3.metric("Window start", str(prices.index[0].date())); c4.metric("Window end", str(prices.index[-1].date()))
    a0 = prices.columns[0]
    st.info(f"**Formula used:** {'R_t = ln(P_t / P_(t-1))' if p['use_log'] else 'R_t = P_t / P_(t-1) - 1'}.  "
            f"Example ({a0}): P(t-1) = {prices[a0].iloc[0]:.2f}, P(t) = {prices[a0].iloc[1]:.2f} → R = {R[a0].iloc[0]:.5f}.  "
            f"Annualised: µ = mean(R) × {ppy};  σ = std(R, ddof=1) × √{ppy}.  Dates are aligned by inner join (only dates where every stock has a price).")
    t = A.asset_table(prices, R, ppy)
    t.insert(0, "N returns", len(R))
    bn = ref_benchmark(p)
    bt = bench_table(p, np.ones(len(p["assets"])) / len(p["assets"]))
    if len(bt):
        sel = bt[bt.Benchmark == bn].set_index("Asset")
        t[f"β vs {bn}"] = sel["β (OLS, excess returns)"].reindex(t.index)
    st.subheader("Per-stock metrics")
    st.dataframe(t.style.format({"Expected return µ (ann.)": "{:.2%}", "Volatility σ (ann.)": "{:.2%}", "CAGR (realised)": "{:.2%}",
                                 "Std. error of µ": "{:.2%}", "Max drawdown": "{:.2%}", f"β vs {bn}": "{:.3f}"}))
    st.caption("µ is the arithmetic mean return × periods per year (the Markowitz input). CAGR is the realised compound rate and is lower than µ. "
               "Std. error of µ = σ/√years: it shrinks as you store more history, which is how estimates improve with new data.")
    st.plotly_chart(px.line(prices / prices.iloc[0] * 100, title="Growth of 100 (price-based, for context only)").update_layout(height=420), width="stretch")
    with st.expander("First 10 returns"):
        st.dataframe(R.head(10).style.format("{:.5f}"))
    st.subheader("Data coverage")
    cov_rows = [dict(Series=k, Kind="stock", First=v.index[0].date(), Last=v.index[-1].date(), Rows=len(v)) for k, v in p["full"].items()]
    cov_rows += [dict(Series=k, Kind="benchmark", First=v.index[0].date(), Last=v.index[-1].date(), Rows=len(v)) for k, v in p["bench_full"].items()]
    st.dataframe(pd.DataFrame(cov_rows), hide_index=True)
    ss.res["Asset metrics"] = t

# ============================================================================ STEP 3
elif step == STEPS[2]:
    p = need_data()
    st.header("Step 3: Correlation, beta & benchmark fit")
    w, wl = weight_vector(p, "w3")
    tab = bench_table(p, w)
    if tab.empty:
        st.error("No benchmark overlaps the stocks' dates."); st.stop()
    st.caption(f"{wl}. All values are on RETURNS (never prices). β comes from OLS on excess returns (R − Rf per period, "
               f"Rf = {p['rf']:.2%} a year); the Cov/Var β is shown next to it as a cross-check. Each pair uses its own overlapping dates (N obs).")
    st.subheader("Asset × benchmark table")
    show = tab.copy()
    st.dataframe(show.style.format({"Correlation ρ": "{:.3f}", "β (OLS, excess returns)": "{:.3f}", "β (Cov/Var)": "{:.3f}", "α (ann.)": "{:.2%}",
                                    "R²": "{:.3f}", "p-value (β)": "{:.4f}"}), hide_index=True, height=360)
    low_n = tab[tab["N obs"] < (50 if p["ppy"] <= 12 else 100)]
    if len(low_n): st.warning("Some pairs have a small overlap (N obs). Check the table.")
    if tab["N obs"].max() - tab["N obs"].min() > 0.1 * tab["N obs"].max():
        st.warning("Overlap counts differ a lot between benchmarks: some benchmarks cover different periods.")
    corr = tab.pivot(index="Asset", columns="Benchmark", values="Correlation ρ")
    order = [a for a in p["assets"]] + ["PORTFOLIO"]
    st.plotly_chart(heat(corr.loc[order], "Correlation: each stock and the portfolio vs each benchmark"), width="stretch")
    pf = tab[tab.Asset == "PORTFOLIO"].sort_values("R²", ascending=False).reset_index(drop=True)
    best = pf.iloc[0]
    st.subheader("Portfolio vs benchmarks (best fit = highest R²)")
    st.dataframe(pf.drop(columns="Asset").style.format({"Correlation ρ": "{:.3f}", "β (OLS, excess returns)": "{:.3f}", "β (Cov/Var)": "{:.3f}",
                                                       "α (ann.)": "{:.2%}", "R²": "{:.3f}", "p-value (β)": "{:.4f}"}), hide_index=True)
    st.success(f"Best-fit benchmark: **{best.Benchmark}** (R² {best['R²']:.3f}, correlation {best['Correlation ρ']:.3f}, β {best['β (OLS, excess returns)']:.3f}, N {best['N obs']}).")
    bp = p["bench"][best.Benchmark]
    Ra, Rb = A.pair_returns(p["prices"], bp, p["use_log"])
    rp = A.portfolio_series(Ra, w)
    ir = A.information_ratio(rp.values, Rb.values, p["ppy"])
    st.write(f"Information ratio vs {best.Benchmark}: **{ir:.3f}** = (µp − µb) / std(Rp − Rb), annualised.")
    st.plotly_chart(heat(p["R"].corr(), "Stock vs stock correlation (returns)", 420), width="stretch")
    win = st.slider("Rolling correlation window (periods)", 20, 250, 60)
    rc = rp.rolling(win).corr(Rb).dropna()
    st.plotly_chart(px.line(rc, title=f"Rolling {win}-period correlation: portfolio vs {best.Benchmark}").update_layout(showlegend=False, height=330), width="stretch")
    asset_c = corr.drop("PORTFOLIO")[best.Benchmark].sort_values()
    st.markdown(f"**Reading:** against {best.Benchmark}, {asset_c.index[-1]} moves most with the index (ρ {asset_c.iloc[-1]:.2f}) and "
                f"{asset_c.index[0]} least (ρ {asset_c.iloc[0]:.2f}). The portfolio's market sensitivity is β {best['β (OLS, excess returns)']:.2f}: "
                f"a 10% index move has typically moved the portfolio about {best['β (OLS, excess returns)']*10:.1f}%, and {best['R²']:.0%} of the portfolio's variance is explained by this index.")
    ss.res["Benchmark stats"] = tab
    ss.res["Asset correlation"] = p["R"].corr()
    ss.res["_best"] = best.Benchmark

# ============================================================================ STEP 4
elif step == STEPS[3]:
    p = need_data()
    st.header("Step 4: Portfolio, covariance & Markowitz optimisation")
    assets, mu, rf, ppy = p["assets"], p["mu"], p["rf"], p["ppy"]
    cn_s, cn_l = A.condition_number(p["cov_sample"]), A.condition_number(p["cov_lw"])
    st.subheader("Covariance estimate")
    ss.setdefault("cov_method", p["cov_default"])
    st.radio("Covariance used", ["Sample covariance", "Ledoit-Wolf shrinkage"], key="cov_method", horizontal=True,
             help="Ledoit-Wolf shrinks noisy estimates toward a stable target. Recommended when history is short relative to the number of stocks.")
    cov, cm = cov_used(p)
    st.caption(f"Condition number: sample {cn_s:,.1f}, Ledoit-Wolf {cn_l:,.1f}. N / assets = {p['n']/len(assets):.1f}. "
               f"The app recommends: **{p['cov_default']}**. Using: **{cm}**.")
    st.subheader("Your weights")
    cw = current_weights(p)
    wdf = pd.DataFrame({"Stock": assets, "Weight %": [cw[a] for a in assets]})
    c1, c2 = st.columns([2, 1])
    ed = c1.data_editor(wdf, hide_index=True, disabled=["Stock"], key="w_editor",
                        column_config={"Weight %": st.column_config.NumberColumn(min_value=0.0, max_value=100.0, step=0.5, format="%.2f")})
    new_w = dict(zip(ed["Stock"], ed["Weight %"].astype(float)))
    if new_w != cw:
        ss.w_user = new_w
    if c2.button("Reset to equal weights"):
        ss.w_user = {a: 100.0 / len(assets) for a in assets}
        ss.pop("w_editor", None); st.rerun()
    tot = sum(ss.w_user.values())
    if abs(tot - 100) > 0.01:
        c2.error(f"Weights sum to {tot:.2f}%. They must sum to 100%.")
        st.stop()
    c2.success("Weights sum to 100%.")
    w_user = np.array([ss.w_user[a] for a in assets]) / 100.0
    cap_pct = st.number_input("Maximum weight per stock for the optimiser (%)", min_value=100.0 / len(assets), max_value=100.0, value=100.0, step=5.0,
                              help="100% = no cap (long-only, fully invested). Lower it to force diversification.")
    cap = cap_pct / 100
    if max(mu) <= rf:
        st.warning("No stock has an expected return above the risk-free rate; the 'max Sharpe' portfolio is the least-negative Sharpe.")
    with st.spinner("Solving efficient frontier..."):
        rec = A.max_sharpe(mu, cov, rf, cap)
        wmin = A.min_variance(cov, cap)
        pts = cached_frontier(tuple(mu), tuple(map(tuple, cov)), cap, 40)
    ss.w_rec = rec
    ss["frontier_pts"] = pts
    mu_f = lambda x: A.portfolio_metrics(x, mu, cov, rf)
    mu_user, mu_rec, mu_min = mu_f(w_user), mu_f(rec), mu_f(wmin)
    bn = ref_benchmark(p)
    bt_u = bench_table(p, w_user); bt_r = bench_table(p, rec)
    beta_of = lambda t: float(t[(t.Asset == "PORTFOLIO") & (t.Benchmark == bn)]["β (OLS, excess returns)"].iloc[0])
    comp = pd.DataFrame({"User-specified": w_user, "Recommended (MPT max Sharpe)": rec, "Difference (Rec − User)": rec - w_user,
                         "Min-variance portfolio": wmin}, index=assets)
    st.subheader("User weights vs recommended (Markowitz) weights")
    st.dataframe(comp.style.format("{:.2%}"))
    met = pd.DataFrame({"User-specified": [mu_user["ret"], mu_user["vol"], mu_user["sharpe"], beta_of(bt_u)],
                        "Recommended": [mu_rec["ret"], mu_rec["vol"], mu_rec["sharpe"], beta_of(bt_r)],
                        "Min variance": [mu_min["ret"], mu_min["vol"], mu_min["sharpe"], np.nan]},
                       index=["Expected return µp", "Volatility σp", f"Sharpe (Rf {rf:.2%})", f"Beta vs {bn}"])
    st.dataframe(met.style.format({"User-specified": "{:.4f}", "Recommended": "{:.4f}", "Min variance": "{:.4f}"}))
    st.caption("µp = wᵀµ,  σp = √(wᵀΣw),  Sharpe = (µp − Rf)/σp.  Variance = " + f"{mu_user['vol']**2:.6f} (user), {mu_rec['vol']**2:.6f} (recommended).")
    st.markdown(f"**Recommendation:** recommended weights reach Sharpe **{mu_rec['sharpe']:.3f}** vs **{mu_user['sharpe']:.3f}** for your weights. "
                + "Largest suggested changes: " + ", ".join(f"{a} {d:+.1%}" for a, d in comp["Difference (Rec − User)"].reindex(
                    comp["Difference (Rec − User)"].abs().sort_values(ascending=False).index).head(3).items()) + ".")
    if st.button("Apply recommended weights", help="Replaces your weights with the recommended ones. Nothing changes unless you press this."):
        ss.w_user = {a: float(round(x * 100, 4)) for a, x in zip(assets, rec)}
        ss.pop("w_editor", None); st.rerun()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[x[0] for x in pts], y=[x[1] for x in pts], mode="lines+markers", name="Efficient frontier"))
    fig.add_trace(go.Scatter(x=np.sqrt(np.diag(cov)), y=mu, mode="markers+text", text=assets, textposition="top center", name="Single stocks"))
    fig.add_trace(go.Scatter(x=[mu_user["vol"]], y=[mu_user["ret"]], mode="markers", marker=dict(size=14, symbol="diamond"), name="Your portfolio"))
    fig.add_trace(go.Scatter(x=[mu_rec["vol"]], y=[mu_rec["ret"]], mode="markers", marker=dict(size=16, symbol="star"), name="Max Sharpe (recommended)"))
    fig.add_trace(go.Scatter(x=[mu_min["vol"]], y=[mu_min["ret"]], mode="markers", marker=dict(size=12, symbol="square"), name="Min variance"))
    fig.update_layout(title="Efficient frontier (long-only)", xaxis_title="Volatility σ (annual)", yaxis_title="Expected return µ (annual)",
                      xaxis_tickformat=".0%", yaxis_tickformat=".0%", height=480)
    st.plotly_chart(fig, width="stretch")
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.pie(names=assets, values=w_user, title="Allocation: your weights", hole=.35), width="stretch")
    c2.plotly_chart(px.pie(names=assets, values=rec, title="Allocation: recommended weights", hole=.35), width="stretch")
    # drawdown / growth curves
    rp_user = A.portfolio_series(p["R"], w_user)
    curve = pd.DataFrame({"Your portfolio": (1 + rp_user).cumprod() * 100})
    best = ss.res.get("_best", bn)
    bpx = p["bench"][bn]
    curve[bn] = bpx.reindex(curve.index).ffill() / bpx.reindex(curve.index).ffill().iloc[0] * 100 if not p["use_log"] else np.nan
    dd = curve / curve.cummax() - 1
    st.plotly_chart(px.line(curve, title="Growth of 100 (constant weights, rebalanced each period)").update_layout(height=380), width="stretch")
    st.plotly_chart(px.area(dd["Your portfolio"], title="Portfolio drawdown").update_layout(yaxis_tickformat=".0%", height=300, showlegend=False), width="stretch")
    ss.res["Weights"] = comp; ss.res["Portfolio metrics"] = met
    ss.res["Frontier"] = pd.DataFrame({"Volatility": [x[0] for x in pts], "Return": [x[1] for x in pts], "Sharpe": [(x[1] - rf) / x[0] for x in pts]})
    ss.res["Covariance used"] = pd.DataFrame(cov, index=assets, columns=assets)
    ss.res["_cov_method"] = cm

# ============================================================================ STEP 5
elif step == STEPS[4]:
    p = need_data()
    st.header("Step 5: Monte Carlo simulation")
    cov, cm = cov_used(p)
    w, wl = weight_vector(p, "w5")
    m = A.portfolio_metrics(w, p["mu"], cov, p["rf"])
    st.caption(f"Inputs: {wl}; µp {m['ret']:.2%}, σp {m['vol']:.2%} (from the {cm.lower()}); Rf {p['rf']:.2%}. "
               "Model: geometric Brownian motion, S(t+1) = S(t)·exp[(µ − σ²/2)Δt + σ√Δt·ε], Δt = 1/252.")
    c1, c2, c3, c4 = st.columns(4)
    init = c1.number_input("Initial value (₹)", 1000.0, 1e10, 100000.0, 1000.0)
    days = c2.number_input("Horizon (trading days)", 20, 1260, 250, 10)
    npaths = c3.number_input("Simulated paths (min 10,000)", 10000, 50000, 10000, 5000)
    seed = c4.number_input("Random seed", 0, 10 ** 6, 42)
    too_big = int(npaths) * int(days) > 12_000_000
    if too_big:
        st.error("Paths × days is too large for this server (limit 12 million, e.g. 10,000 paths × 1,200 days). Reduce one of them.")
    if st.button("Run Monte Carlo", type="primary", disabled=too_big):
        with st.spinner("Simulating..."):
            ss.res["mc"] = A.monte_carlo(w, m["ret"], m["vol"], int(days), int(npaths), int(seed), init, p["rf"])
            ss.res["mc"]["weights_label"] = wl
    mc = ss.res.get("mc")
    if mc:
        s = mc["stats"]
        st.caption(f"Last run: {s['paths']:,} paths, {s['days']} days, weights: {mc.get('weights_label')}, µ {s['mu_used']:.2%}, σ {s['sigma_used']:.2%}.")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Median final value", f"₹{s['median_terminal']:,.0f}"); c2.metric("5th – 95th percentile", f"₹{s['p5']:,.0f} – ₹{s['p95']:,.0f}")
        c3.metric("95% VaR (loss vs start)", f"₹{s['var95_abs']:,.0f} ({s['var95_pct']:.1%})"); c4.metric("Probability of loss", f"{s['prob_loss']:.1%}")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Mean final value", f"₹{s['mean_terminal']:,.0f}", help=f"Theory: S0·exp(µT) = ₹{s['analytic_mean_terminal']:,.0f}")
        c2.metric("95% CVaR", f"{s['cvar95_pct']:.1%}"); c3.metric(f"P(below Rf growth ₹{s['rf_terminal']:,.0f})", f"{s['prob_below_rf']:.1%}")
        c4.metric("Median max drawdown", f"{s['median_max_drawdown']:.1%}")
        x = np.arange(s["days"] + 1)
        fig = go.Figure()
        for i in range(25):
            fig.add_trace(go.Scatter(x=x, y=mc["sample_paths"][i], mode="lines", line=dict(width=.6, color="rgba(120,120,120,.35)"), showlegend=False, hoverinfo="skip"))
        for q, col in ((5, "red"), (25, "orange"), (50, "black"), (75, "orange"), (95, "green")):
            fig.add_trace(go.Scatter(x=x, y=mc["pct"][q], mode="lines", name=f"{q}th pct", line=dict(color=col, width=2)))
        fig.update_layout(title="Simulated portfolio value paths", xaxis_title="Trading day", yaxis_title="₹", height=440)
        st.plotly_chart(fig, width="stretch")
        c1, c2 = st.columns(2)
        h = px.histogram(mc["terminal"], nbins=80, title="Distribution of final portfolio value"); h.add_vline(x=init, line_dash="dash"); h.update_layout(showlegend=False, height=360)
        c1.plotly_chart(h, width="stretch")
        c2.plotly_chart(px.histogram(mc["vol"], nbins=60, title="Distribution of realised annual volatility per path").update_layout(showlegend=False, height=360), width="stretch")
        st.write("Single example path (sanity check): first values", np.round(mc["sample_path"][:6], 2), "... final", round(float(mc["sample_path"][-1]), 2))
        ss.res["Monte Carlo stats"] = pd.Series(s).to_frame("value")
        ss.res["Monte Carlo percentiles"] = pd.DataFrame({f"p{q}": v for q, v in mc["pct"].items()}).rename_axis("day")

# ============================================================================ STEP 6
elif step == STEPS[5]:
    p = need_data()
    st.header("Step 6: Stress testing")
    w, wl = weight_vector(p, "w6")
    st.caption(f"{wl}. Historical windows replay today's weights through the uploaded history (full stored history, not trimmed by the start date); "
               "a window is only tested if every stock has data across it.")
    names = list(A.HIST_WINDOWS)
    chosen = st.multiselect("Historical crashes", names, default=names)
    c1, c2, c3 = st.columns(3)
    cn_ = c1.text_input("Custom window name", "Custom"); ca = c2.date_input("Custom start", dt.date(2022, 1, 1)); cb = c3.date_input("Custom end", dt.date(2022, 6, 30))
    use_custom = st.checkbox("Include custom window")
    st.subheader("Hypothetical shock")
    c1, c2 = st.columns(2)
    shock = c1.number_input("Shock size (%)", -99.0, 99.0, -30.0, 1.0) / 100
    smode = c2.radio("How is the shock applied?", ["Every stock falls by the shock % (direct)", "Market shock applied through each stock's beta"])
    bn = ref_benchmark(p)
    ov = st.data_editor(pd.DataFrame({"Stock": p["assets"], "Own shock % (optional, overrides above)": [None] * len(p["assets"])}),
                        hide_index=True, disabled=["Stock"], key="ov_editor")
    if st.button("Run stress tests", type="primary"):
        wins = {n: A.HIST_WINDOWS[n] for n in chosen}
        if use_custom: wins[cn_] = (ca, cb)
        hist, contrib = A.historical_stress(p["full"], w, p["ppy"], wins, p["bench_full"], p["use_log"])
        bt = bench_table(p, w)
        betas = bt[(bt.Benchmark == bn) & (bt.Asset != "PORTFOLIO")].set_index("Asset")["β (OLS, excess returns)"].reindex(p["assets"]).values
        b_use = np.ones(len(p["assets"])) if smode.startswith("Every") else betas
        o = {r["Stock"]: r.iloc[1] / 100 for _, r in ov.iterrows() if pd.notna(r.iloc[1])}
        hyp = A.hypothetical_shock(w, p["assets"], b_use, shock, o)
        ss.res["stress"] = dict(hist=hist, contrib=contrib, hyp=hyp, shock=shock, mode=smode, w=w, wl=wl, bn=bn)
    st_ = ss.res.get("stress")
    if st_:
        st.subheader("Historical scenarios")
        h = st_["hist"]
        if h.empty or not h["Covered"].any():
            st.warning("None of the selected windows is covered by every stock's stored data. Fetch/upload earlier history (e.g. from 2007 for 2008) in step 1.")
        pct_cols = [c for c in h.columns if "return" in c.lower() or "drawdown" in c.lower() or "volatility (" in c.lower() or "Worst" in c]
        st.dataframe(h.style.format({c: "{:.2%}" for c in pct_cols} | {"Volatility spike (x)": "{:.2f}"}, na_rep="-"), hide_index=True)
        if not st_["contrib"].empty:
            cdf = st_["contrib"]
            fig = px.bar(cdf, barmode="group", title="Contribution to loss by stock (sum of weight × stock return over the window)")
            fig.update_layout(yaxis_tickformat=".1%", height=380); st.plotly_chart(fig, width="stretch")
            for n_ in cdf.columns:
                row = h[(h.Scenario == n_)].iloc[0]
                worst = cdf[n_].sort_values().index[0]
                st.write(f"In **{n_}** the portfolio would have changed by **{row['Portfolio return']:.1%}** (max drawdown {row['Max drawdown']:.1%}, volatility ×{row['Volatility spike (x)']:.1f}). "
                         f"Biggest contributor: {worst} ({cdf[n_][worst]:.1%} of portfolio return).")
        hy = st_["hyp"]
        st.subheader("Hypothetical shock")
        st.metric(f"Portfolio impact ({st_['mode'].split(' (')[0]}, shock {st_['shock']:.0%})", f"{hy['portfolio']:.2%}")
        d = pd.DataFrame({"Stock move": hy["asset_moves"], "Weight": st_["w"], "Contribution to portfolio": hy["contributions"]})
        st.dataframe(d.style.format("{:.2%}"))
        fig = px.bar(d["Contribution to portfolio"], title="Loss contribution by stock (hypothetical shock)"); fig.update_layout(yaxis_tickformat=".1%", showlegend=False, height=340)
        st.plotly_chart(fig, width="stretch")
        ss.res["Stress hist"] = h.set_index("Scenario"); ss.res["Stress hypothetical"] = d
        ss.res["Stress contributions"] = st_["contrib"]

# ============================================================================ STEP 7
elif step == STEPS[6]:
    p = need_data()
    st.header("Step 7: Sensitivity analysis")
    w, wl = weight_vector(p, "w7")
    cov, cm = cov_used(p)
    sh = st.number_input("Shock size (±%)", 1.0, 50.0, 5.0, 1.0) / 100
    st.caption("Each stock's expected return µ is moved ±x% (relative: µ × (1 ± x)), then its volatility σ ±x% (correlations kept). One stock at a time. "
               "CAGR is approximated as µp − σp²/2.")
    if st.button("Run sensitivity", type="primary"):
        base, df, rank = A.sensitivity(w, p["mu"], cov, p["rf"], p["assets"], sh)
        ss.res["sens"] = dict(base=base, df=df, rank=rank, wl=wl, sh=sh)
    sd = ss.res.get("sens")
    if sd:
        base, df, rank = sd["base"], sd["df"], sd["rank"]
        st.write(f"Baseline ({sd['wl']}): return {base['ret']:.2%}, volatility {base['vol']:.2%}, Sharpe {base['sharpe']:.3f}, CAGR≈{base['cagr']:.2%}.")
        metric = st.selectbox("Tornado metric", ["Sharpe", "Volatility", "CAGR"])
        dcol = {"Sharpe": "dSharpe", "Volatility": "dVol", "CAGR": "dCAGR"}[metric]
        c1, c2 = st.columns(2)
        for col, param in ((c1, "Expected return µ"), (c2, "Volatility σ")):
            sub = df[df.Parameter == param].pivot(index="Asset", columns="Change", values=dcol)
            sub["swing"] = sub.abs().max(axis=1)
            sub = sub.sort_values("swing")
            fig = go.Figure()
            for chg in [c for c in sub.columns if c != "swing"]:
                fig.add_trace(go.Bar(y=sub.index, x=sub[chg], orientation="h", name=chg))
            fig.update_layout(barmode="relative", title=f"Tornado: change in {metric} when {param} changes ±{sd['sh']:.0%}", height=420)
            col.plotly_chart(fig, width="stretch")
        top = rank.index[0]
        r = rank.iloc[0]
        st.success(f"Most sensitive stock (largest Sharpe swing): **{top}** (swing {r.sharpe_swing:.3f} Sharpe, {r.vol_swing:.2%} vol, {r.cagr_swing:.2%} CAGR).")
        ex = df[(df.Asset == top) & (df.Parameter == "Expected return µ") & (df.Change.str.startswith("-"))].iloc[0]
        st.write(f"Example: cutting {top}'s expected return by {sd['sh']:.0%} moves portfolio Sharpe from {base['sharpe']:.3f} to {ex['Sharpe']:.3f} "
                 f"({(ex['Sharpe']/base['sharpe']-1):+.1%}).")
        st.dataframe(df.style.format({c: "{:.4f}" for c in ["Return", "Volatility", "Sharpe", "CAGR", "dSharpe", "dVol", "dCAGR", "dReturn"]}), hide_index=True, height=300)
        st.dataframe(rank.style.format("{:.4f}"))
        ss.res["Sensitivity"] = df.set_index("Asset"); ss.res["Sensitivity ranking"] = rank

# ============================================================================ STEP 8
elif step == STEPS[7]:
    p = need_data()
    st.header("Step 8: What-if scenarios")
    w, wl = weight_vector(p, "w8")
    cov, cm = cov_used(p)
    bn = ref_benchmark(p)
    facs = p["factors"]
    st.caption("A scenario says what happens to the market (benchmark) and, if you uploaded macro factors, to each factor (in the factor's own units, e.g. +2 = +2 percentage points). "
               "Each stock's response comes from a regression of its returns on the market and the factor changes, measured on your data. "
               "'Scenario return' = expected annual return + the instant scenario move; 'drawdown' = that move if negative.")
    base_cols = {"Scenario": ["Market -10%", "Market +10%", "Crash with volatility x2"], "Market move %": [-10.0, 10.0, -20.0], "Market vol multiplier": [1.0, 1.0, 2.0]}
    reg = None
    if facs is not None and not facs.empty:
        reg = A.factor_regression(p["full"], p["bench_full"][bn], facs, p["factor_levels"])
        if reg is None:
            st.warning("Not enough overlapping factor observations (need about 24+). Factor effects are switched off; market scenarios still work.")
        else:
            for f in reg["factor_names"]:
                base_cols[f"{f} change"] = [0.0, 0.0, 0.0]
            st.info(f"Factor regression uses {reg['n']} observations on the factor calendar.")
    else:
        st.info("No macro factor file was selected, so only market scenarios are available (add factors in step 1 to test e.g. rates +2).")
    sc = st.data_editor(pd.DataFrame(base_cols), num_rows="dynamic", hide_index=True, key="sc_editor")
    if st.button("Run what-if analysis", type="primary"):
        bt = bench_table(p, w)
        pb = float(bt[(bt.Asset == "PORTFOLIO") & (bt.Benchmark == bn)]["β (OLS, excess returns)"].iloc[0])
        Ra, Rb = A.pair_returns(p["prices"], p["bench"][bn], p["use_log"])
        sig_m = float(Rb.std(ddof=1) * np.sqrt(p["ppy"]))
        m = A.portfolio_metrics(w, p["mu"], cov, p["rf"])
        resid = float(np.sqrt(max(m["vol"] ** 2 - (pb * sig_m) ** 2, 0)))
        if reg is not None:
            coef = reg["coef"]
        else:
            coef = pd.DataFrame({"Market": bt[(bt.Benchmark == bn) & (bt.Asset != "PORTFOLIO")].set_index("Asset")["β (OLS, excess returns)"]}).reindex(p["assets"])
        rows = []
        for _, r in sc.dropna(subset=["Scenario"]).iterrows():
            fm = {f: float(r[f"{f} change"]) for f in (reg["factor_names"] if reg else []) if pd.notna(r.get(f"{f} change"))}
            o = A.whatif(w, p["assets"], coef, float(r["Market move %"]) / 100, fm, float(r["Market vol multiplier"]), sig_m, pb, resid)
            scen_ret = m["ret"] + o["impact"]
            rows.append({"Scenario": r["Scenario"], "Instant portfolio move": o["impact"], "Drawdown": min(o["impact"], 0.0),
                         "Baseline return µp": m["ret"], "Scenario return": scen_ret, "Baseline volatility": m["vol"], "Scenario volatility": o["new_vol"],
                         "Baseline Sharpe": m["sharpe"], "Scenario Sharpe": (scen_ret - p["rf"]) / o["new_vol"]})
        ss.res["whatif"] = pd.DataFrame(rows).set_index("Scenario"); ss.res["_whatif_meta"] = dict(wl=wl, beta=pb, bn=bn, sig_m=sig_m)
    wi = ss.res.get("whatif")
    if wi is not None and len(wi):
        meta = ss.res["_whatif_meta"]
        st.caption(f"{meta['wl']}; portfolio beta vs {meta['bn']} = {meta['beta']:.3f}; benchmark vol {meta['sig_m']:.2%}. Volatility scenario: "
                   "σ = √[(β·k·σm)² + σresidual²] with k the market vol multiplier.")
        st.dataframe(wi.style.format({c: "{:.2%}" for c in wi.columns if "Sharpe" not in c} | {"Baseline Sharpe": "{:.3f}", "Scenario Sharpe": "{:.3f}"}))
        c1, c2 = st.columns(2)
        fig = go.Figure([go.Bar(x=wi.index, y=wi["Instant portfolio move"], name="Instant move"), go.Bar(x=wi.index, y=wi["Drawdown"], name="Drawdown")])
        fig.update_layout(title="Scenario comparison: portfolio move and drawdown", yaxis_tickformat=".0%", barmode="group", height=360); c1.plotly_chart(fig, width="stretch")
        fig = go.Figure([go.Bar(x=wi.index, y=wi["Baseline volatility"], name="Baseline vol"), go.Bar(x=wi.index, y=wi["Scenario volatility"], name="Scenario vol")])
        fig.update_layout(title="Scenario comparison: volatility", yaxis_tickformat=".0%", barmode="group", height=360); c2.plotly_chart(fig, width="stretch")
        for n_, r in wi.iterrows():
            st.write(f"**{n_}:** instant move {r['Instant portfolio move']:.2%}; volatility {r['Baseline volatility']:.1%} → {r['Scenario volatility']:.1%}; "
                     f"Sharpe {r['Baseline Sharpe']:.2f} → {r['Scenario Sharpe']:.2f}.")
        ss.res["What-if"] = wi

# ============================================================================ STEP 9
elif step == STEPS[8]:
    p = need_data()
    st.header("Step 9: Export & stored data")
    ready = [k for k in ("Asset metrics", "Benchmark stats", "Weights", "Monte Carlo stats", "Stress hist", "Sensitivity", "What-if") if k in ss.res]
    missing = [k for k in ("Asset metrics", "Benchmark stats", "Weights", "Monte Carlo stats", "Stress hist", "Sensitivity", "What-if") if k not in ss.res]
    st.write("Included in the export: " + (", ".join(ready) or "nothing yet") + (". **Not yet run (visit those steps first):** " + ", ".join(missing) if missing else "."))
    if st.button("Build Excel report"):
        rf = p["rf"]
        meta = pd.DataFrame({"value": [p["rf"], "Simple" if not p["use_log"] else "Log", p["ppy"], p["n"], str(p["prices"].index[0].date()), str(p["prices"].index[-1].date()),
                                       ss.res.get("_cov_method", p["cov_default"]), p["start_label"], dt.datetime.now().isoformat(timespec="seconds")]},
                            index=["Risk-free rate", "Return type", "Periods per year", "Return observations", "Window start", "Window end", "Covariance", "Start-date setting", "Created"])
        tables = {"Summary": meta}
        tables["Portfolio metrics"] = ss.res.get("Portfolio metrics", pd.DataFrame())
        for k in ("Asset metrics", "Benchmark stats", "Asset correlation", "Weights", "Frontier", "Covariance used", "Monte Carlo stats", "Monte Carlo percentiles",
                  "Stress hist", "Stress hypothetical", "Stress contributions", "Sensitivity", "Sensitivity ranking", "What-if"):
            if k in ss.res and len(ss.res[k]): tables[k] = ss.res[k]
        tables = {k: v for k, v in tables.items() if len(v)}
        tables["Returns data"] = p["R"]
        tables["Prices data"] = p["prices"]
        charts = []
        if "Weights" in tables:
            charts.append(dict(kind="pie", sheet="Weights", title="Allocation (user weights)", y=["User-specified"]))
            charts.append(dict(kind="pie", sheet="Weights", title="Allocation (recommended weights)", y=["Recommended (MPT max Sharpe)"]))
        if "Frontier" in tables: charts.append(dict(kind="scatter", sheet="Frontier", title="Efficient frontier", x="Volatility", y=["Return"], xtitle="Volatility", ytitle="Return"))
        if "Asset correlation" in tables: charts.append(dict(kind="heatmap", sheet="Asset correlation"))
        if "Monte Carlo percentiles" in tables: charts.append(dict(kind="line", sheet="Monte Carlo percentiles", title="Monte Carlo percentile paths", y=list(tables["Monte Carlo percentiles"].columns), xtitle="Day"))
        if "Stress hist" in tables and "Portfolio return" in tables["Stress hist"].columns:
            charts.append(dict(kind="column", sheet="Stress hist", title="Historical stress: portfolio return", y=["Portfolio return"]))
        if "Stress hypothetical" in tables: charts.append(dict(kind="column", sheet="Stress hypothetical", title="Hypothetical shock: contribution", y=["Contribution to portfolio"]))
        if "Sensitivity ranking" in tables: charts.append(dict(kind="bar", sheet="Sensitivity ranking", title="Sharpe swing by stock", y=["sharpe_swing"]))
        if "What-if" in tables: charts.append(dict(kind="column", sheet="What-if", title="What-if: instant portfolio move", y=["Instant portfolio move"]))
        if "Benchmark stats" in tables: pass
        ss["xlsx"] = EX.build_excel(tables, charts)
        st.success("Report built.")
    if ss.get("xlsx"):
        st.download_button("Download Excel report", ss["xlsx"], file_name=f"portfolio_analysis_{dt.date.today()}.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    st.divider()
    st.subheader("Stored data (local database)")
    st.caption("Database: private to this browser session (online version)." if CLOUD else f"Database file: {DB.current_path()}")
    for kind in ("stock", "benchmark"):
        st.dataframe(DB.list_names(kind), hide_index=True)
    hist = DB.run_history()
    if not hist.empty:
        st.subheader("How estimates evolve as data is added (each processing run is saved)")
        st.dataframe(hist.style.format({"mu": "{:.2%}", "sigma": "{:.2%}", "se_mu": "{:.2%}", "beta": "{:.3f}"}), hide_index=True, height=260)
        fig = px.line(hist, x="run", y="mu", color="asset", markers=True, title="Expected return µ by run"); fig.update_layout(yaxis_tickformat=".0%", height=340)
        st.plotly_chart(fig, width="stretch")
    st.download_button("Save my data (backup .db file)", DB.backup_bytes(), file_name=f"portfolio_backup_{dt.date.today()}.db",
                       help="Keep this file. Next time, restore it in step 1 and the app continues with all your stored history.")
    if st.button("Export database to CSV (zip)"):
        d = tempfile.mkdtemp(); DB.export_csv(d)
        b = io.BytesIO()
        with zipfile.ZipFile(b, "w") as z:
            for f in os.listdir(d): z.write(os.path.join(d, f), f)
        ss["dbzip"] = b.getvalue()
    if ss.get("dbzip"):
        st.download_button("Download CSV zip", ss["dbzip"], file_name="portfolio_database_csv.zip", mime="application/zip")
    with st.expander("Delete a stored series"):
        kind = st.selectbox("Type", ["stock", "benchmark"]); nm = st.selectbox("Name", list(DB.list_names(kind).name))
        if st.button("Delete", type="secondary") and nm:
            DB.delete_name(kind, nm); st.rerun()

# ============================================================================ STEP 10
else:
    p = need_data()
    st.header("Step 10: Diagnostics")
    w_user = np.array([current_weights(p)[a] for a in p["assets"]]) / 100.0
    if abs(w_user.sum() - 1) > 1e-4:
        st.error("Your weights do not sum to 100% (step 4)."); st.stop()
    cov, cm = cov_used(p)
    pts = ss.get("frontier_pts"); rec = ss.get("w_rec")
    fr = None if pts is None else [(s, r, np.array(x)) for s, r, x in pts]
    out = A.validation_suite(p["R"], p["prices"], w_user, p["mu"], cov, p["cov_sample"], p["ppy"], p["rf"], p["bench"], p["use_log"], fr, rec)
    d = pd.DataFrame(out)
    st.dataframe(d.style.map(lambda v: {"PASS": "background-color:#c8f7c5", "FAIL": "background-color:#f7c5c5", "WARN": "background-color:#fff3b0"}.get(v, ""), subset=["Status"]),
                 hide_index=True, width="stretch")
    if (d.Status == "FAIL").any(): st.error("At least one check FAILED. Do not rely on the numbers until it is resolved.")
    elif (d.Status == "WARN").any(): st.warning("Warnings present: read the Detail column.")
    else: st.success("All automated checks passed.")
    st.subheader("Audit log")
    for a in ss.audit: st.write(a)
    ss.res["Diagnostics"] = d.set_index("Check")
    st.subheader("How to verify any number yourself")
    st.markdown("""
1. **Return**: pick any stock and date. R = Price today ÷ Price previous day − 1. Compare with *Step 2 → First 10 returns*.
2. **µ and σ**: average the stock's daily returns × 252, and the standard deviation × √252. Excel: `=AVERAGE(range)*252`, `=STDEV.S(range)*SQRT(252)`.
3. **Beta**: `=SLOPE(stock_returns, benchmark_returns)` on the same dates equals the Cov/Var beta shown (and the regression beta).
4. **Sharpe**: (µp − Rf) ÷ σp. Rf is the number you typed.
5. **Optimiser**: the recommended Sharpe must be ≥ the Sharpe of your weights and of every frontier point (Diagnostics checks this).
6. **Monte Carlo**: mean final value ≈ start × e^(µ×T) (shown beside the mean).
""")
