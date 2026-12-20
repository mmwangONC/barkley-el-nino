"""Page 4 - did the El Nino signal arrive by the ocean or by the atmosphere?

Neah Bay non-tidal sea level is split into three parts, the classical way
(Enfield & Allen 1980; Chelton & Davis 1982; Hermann et al. 2009):

  1. inverse barometer  eta_IB = -(P - P_mean) / (rho g)        (fixed, not fitted; 0.995 cm/hPa)
  2. local/regional wind: Bakun index anomaly passed through a one-sided exponential
     memory (e-folding tau days, tau chosen on 2008-25), regression coefficient fitted
     on 2008-25 deseasoned daily data
  3. residual = what neither the air pressure nor the regional wind explains: the part
     that can have come along the coast from the south (coastal-trapped waves) or from
     offshore, plus steric and other unmodelled terms.

Part 1+2 is the atmospheric pathway (an El Nino teleconnection acts through the
Aleutian Low on these winds and pressures); part 3, when it is coherent with gauges
to the south, is the oceanic pathway. Everything is deseasoned with the 2008-25
same-day mean.
"""
import os
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, matplotlib.dates as mdates
from scipy import stats
import lib, style as S
from fig_deep import bakun

YEAR = 2026
NEAH, CRESCENT = 9443090, 9419750
BASE = (2008, 2025)
CM_PER_HPA = 100.0 / (1025.0 * 9.81) * 100.0   # 0.995 cm per hPa


def _anom(s, smooth=15):
    cl = lib.doy_clim(s, BASE, smooth=smooth)
    idx = s.index
    m = pd.Series(cl["mean"].values, index=cl.index)
    doy = np.minimum(idx.dayofyear, 365)
    return s - m.reindex(doy).values


def _memory(x, tau):
    """y(t) = sum_j exp(-j/tau) x(t-j), j>=0, gaps treated as zero anomaly."""
    a = np.exp(-1.0 / tau)
    v = x.fillna(0).values
    y = np.empty_like(v)
    acc = 0.0
    for i, xi in enumerate(v):
        acc = a * acc + xi
        y[i] = acc
    out = pd.Series(y * (1 - a), index=x.index)
    return out


def decompose():
    eta = lib.nontidal_daily(NEAH)
    W = lib.ndbc("46087")
    P = W["PRES"].where((W["PRES"] > 940) & (W["PRES"] < 1060)).resample("D").mean()
    B = bakun()
    df = pd.concat([eta.rename("eta"), P.rename("P"), B.rename("bk")], axis=1)["2008":]
    df["eta_a"] = _anom(df["eta"])
    df["ib"] = -(df["P"] - df["P"][f"{BASE[0]}":f"{BASE[1]}"].mean()) * CM_PER_HPA
    df["ib_a"] = _anom(df["ib"])
    df["bk_a"] = _anom(df["bk"])
    base = df[f"{BASE[0]}":f"{BASE[1]}"]
    best = None
    for tau in (1, 2, 3, 4, 5, 6, 8, 10, 14):
        m = _memory(df["bk_a"], tau)
        ok = pd.concat([(base["eta_a"] - base["ib_a"]).rename("y"), m[base.index].rename("x")], axis=1).dropna()
        f = stats.linregress(ok["x"], ok["y"])
        if best is None or f.rvalue ** 2 > best[1].rvalue ** 2:
            best = (tau, f, len(ok))
    tau, f, n = best
    df["wind"] = f.slope * _memory(df["bk_a"], tau) + f.intercept
    df["resid"] = df["eta_a"] - df["ib_a"] - df["wind"]
    ok = df[f"{BASE[0]}":f"{BASE[1]}"][["eta_a", "ib_a", "wind"]].dropna()
    r2_all = 1 - np.var(ok["eta_a"] - ok["ib_a"] - ok["wind"]) / np.var(ok["eta_a"])
    return df, dict(tau=tau, slope=f.slope, r=f.rvalue, n=n, r2_all=r2_all)


def fig_pathway(out, t0="2026-07-01"):
    df, fit = decompose()
    cc = lib.nontidal_daily(CRESCENT)
    df["cc_a"] = _anom(cc).reindex(df.index)
    sm = df[["eta_a", "ib_a", "wind", "resid", "cc_a"]].rolling(15, center=True, min_periods=8).mean()
    w = sm[t0:]
    # autumn means by year, residual and total
    au = {}
    for y in range(2008, YEAR + 1):
        q = df[f"{y}-10-15":f"{y}-12-15"]
        if q["resid"].notna().sum() >= 30:
            au[y] = (q["eta_a"].mean(), q["ib_a"].mean(), q["wind"].mean(), q["resid"].mean())
    A = pd.DataFrame(au, index=["total", "ib", "wind", "resid"]).T
    # lagged correlation of the 30-day-smoothed residual with Crescent City (ocean pathway test)
    lagc = {}
    x = df["resid"].rolling(31, center=True, min_periods=20).mean()
    yv = df["cc_a"].rolling(31, center=True, min_periods=20).mean()
    for L in range(0, 31, 2):
        z = pd.concat([x, yv.shift(L)], axis=1)[f"{BASE[0]}":f"{BASE[1]}"].dropna()
        lagc[L] = z.corr().iloc[0, 1]
    Lbest = max(lagc, key=lagc.get)

    fig = plt.figure(figsize=(7.2, 5.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], hspace=0.55, wspace=0.32, left=0.09, right=0.98, top=0.93, bottom=0.1)
    a = fig.add_subplot(gs[0, :])
    a.axhline(0, color=S.GREY, lw=0.6)
    a.plot(w.index, w["eta_a"], color="k", lw=1.6, label="total (observed)")
    a.plot(w.index, w["ib_a"], color=S.PURPLE, lw=1, label="air pressure (inverse barometer)")
    a.plot(w.index, w["wind"], color=S.BLUE, lw=1, label=f"regional wind (Bakun, {fit['tau']}-day memory)")
    a.plot(w.index, w["resid"], color=S.RED, lw=1.4, label="residual: not explained locally")
    a.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    a.set_ylabel("Anomaly (cm)")
    a.legend(loc="upper left", ncol=2, fontsize=7)
    a.set_title(f"Neah Bay sea-level anomaly in 2026, split by cause (15-day means, vs {BASE[0]}–{BASE[1]})", loc="left")
    S.letter(a, "a", dx=-0.07)
    b = fig.add_subplot(gs[1, 0])
    yrs = A.index.values
    b.bar(yrs - 0.2, A["total"], width=0.4, color="#9e9e9e", label="total")
    b.bar(yrs + 0.2, A["resid"], width=0.4, color=[S.RED if y == YEAR else "#f4a582" for y in yrs], label="residual")
    b.axhline(0, color=S.GREY, lw=0.6)
    b.set_ylabel("15 Oct–15 Dec mean (cm)")
    b.set_title("Each autumn: total and residual", loc="left"); b.legend(loc="upper left", fontsize=7)
    b.set_xticks([y for y in yrs if y % 3 == 2]); S.letter(b, "b", dx=-0.2)
    c = fig.add_subplot(gs[1, 1])
    c.plot(list(lagc.keys()), list(lagc.values()), "o-", color=S.RED, ms=3, lw=1)
    c.axhline(0, color=S.GREY, lw=0.6)
    c.set_xlabel("Crescent City leads by (days)"); c.set_ylabel("r, 30-day means, 2008–25")
    c.set_title("Residual vs Crescent City", loc="left"); S.letter(c, "c", dx=-0.2)
    S.save(fig, os.path.join(out, "fig_pathway.png"))

    y26 = A.loc[YEAR] if YEAR in A.index else None
    base_res = A.loc[BASE[0]:BASE[1], "resid"]
    rank = int((A["resid"] > (y26["resid"] if y26 is not None else np.inf)).sum()) + 1 if y26 is not None else None
    nov = df[f"{YEAR}-11-08":f"{YEAR}-11-22"][["eta_a", "ib_a", "wind", "resid"]].mean()
    return {"pw_tau": fit["tau"], "pw_r": round(fit["r"], 2), "pw_n": fit["n"], "pw_r2": int(round(100 * fit["r2_all"])),
            "pw_slope": round(fit["slope"], 3),
            "pw_au_total": round(float(y26["total"]), 1) if y26 is not None else None,
            "pw_au_ib": round(float(y26["ib"]), 1) if y26 is not None else None,
            "pw_au_wind": round(float(y26["wind"]), 1) if y26 is not None else None,
            "pw_au_resid": round(float(y26["resid"]), 1) if y26 is not None else None,
            "pw_au_rank": rank, "pw_au_nyears": len(A),
            "pw_top_year": int(A.drop(index=YEAR, errors="ignore")["resid"].idxmax()),
            "pw_base_resid": f"{base_res.min():.1f} to {base_res.max():.1f}",
            "pw_nov_total": round(float(nov["eta_a"]), 1), "pw_nov_ib": round(float(nov["ib_a"]), 1),
            "pw_nov_wind": round(float(nov["wind"]), 1), "pw_nov_resid": round(float(nov["resid"]), 1),
            "pw_cc_lag": Lbest, "pw_cc_r": round(lagc[Lbest], 2),
            "pw_cc_kmd": int(round(700 / Lbest, -1)) if Lbest > 0 else None,
            "pw_cc_ms": f"{700e3 / (Lbest * 86400):.1f}" if Lbest > 0 else None,
            "pw_last": df["resid"].dropna().index.max().strftime("%d %b %Y")}


def band_check(out, df, fit):
    """Ryan & Noble (2006) test: does the sea-level response to the alongshore wind grow with period, and does the single
    exponential memory capture that? Cross-spectral gain of pressure-corrected Neah Bay sea level on the Bakun anomaly by band
    (Welch, 360-day segments inside continuous runs, 2008-25), against the gain of the fitted memory model; then the autumn-2026
    residual recomputed with a second, longer memory. Also the pressure coefficient fitted to monthly means (Roden 1966)."""
    from scipy import signal
    y = df["eta_a"] - df["ib_a"]
    z = pd.concat([y.rename("y"), df["bk_a"].rename("x")], axis=1)[f"{BASE[0]}":f"{BASE[1]}"].interpolate(limit=5, limit_area="inside")
    ok = z.notna().all(axis=1); g = (ok != ok.shift()).cumsum()
    Sxx = Syy = Sxy = 0
    for _, s in z[ok].groupby(g[ok]):
        n = len(s) // 360
        if n < 1:
            continue
        f_, pxy = signal.csd(s["x"].values, s["y"].values, fs=1.0, nperseg=360, detrend="linear")
        _, pxx = signal.welch(s["x"].values, fs=1.0, nperseg=360, detrend="linear")
        _, pyy = signal.welch(s["y"].values, fs=1.0, nperseg=360, detrend="linear")
        Sxx = Sxx + pxx * n; Syy = Syy + pyy * n; Sxy = Sxy + pxy * n
    per = 1 / np.maximum(f_, 1e-9)
    a = np.exp(-1.0 / fit["tau"])
    mgain = lambda P_: abs(fit["slope"]) * abs((1 - a) / (1 - a * np.exp(-2j * np.pi / P_)))
    bands = [("2–10 d", 2, 10), ("10–30 d", 10, 30), ("30–120 d", 30, 120)]
    G = []
    for nm, lo, hi in bands:
        k = (per > lo) & (per <= hi)
        h = Sxy[k].sum() / Sxx[k].sum(); c = abs(Sxy[k].sum()) ** 2 / (Sxx[k].sum() * Syy[k].sum())
        mg = np.mean([mgain(P_) for P_ in per[k]])
        G.append((nm, abs(h), c, mg))
    # second, longer memory
    best = None
    for t2 in (20, 30, 45, 60, 90):
        m1 = _memory(df["bk_a"], fit["tau"]); m2 = _memory(df["bk_a"], t2)
        q = pd.concat([y.rename("y"), m1.rename("a"), m2.rename("b")], axis=1)[f"{BASE[0]}":f"{BASE[1]}"].dropna()
        A = np.c_[q["a"], q["b"], np.ones(len(q))]
        cf, *_ = np.linalg.lstsq(A, q["y"].values, rcond=None)
        r2 = 1 - np.var(q["y"] - A @ cf) / np.var(q["y"])
        if best is None or r2 > best[1]:
            best = (t2, r2, cf[0] * m1 + cf[1] * m2 + cf[2])
    t2, r2_2, w2 = best
    q1 = pd.concat([y.rename("y"), df["wind"]], axis=1)[f"{BASE[0]}":f"{BASE[1]}"].dropna()
    r2_1 = 1 - np.var(q1["y"] - q1["wind"]) / np.var(q1["y"])
    res2 = y - w2
    au1 = df["resid"][f"{YEAR}-10-15":f"{YEAR}-12-15"].mean(); au2 = res2[f"{YEAR}-10-15":f"{YEAR}-12-15"].mean()
    # fitted pressure coefficient, monthly means (Roden 1966) and daily
    Pa = df["P"] - df["P"][f"{BASE[0]}":f"{BASE[1]}"].mean()
    ibf = {}
    for fr in ("MS", "D"):
        w = pd.concat([df["eta_a"], Pa], axis=1)[f"{BASE[0]}":f"{BASE[1]}"].resample(fr).mean().dropna()
        ibf[fr] = stats.linregress(w.iloc[:, 1], w.iloc[:, 0]).slope

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(wspace=0.35))
    xs = np.arange(len(G))
    ax.bar(xs - 0.18, [v[1] for v in G], width=0.36, color=S.BLUE, label="observed (cross-spectral)")
    ax.bar(xs + 0.18, [v[3] for v in G], width=0.36, color=S.BAND, edgecolor=S.GREY, label=f"{fit['tau']}-day memory model")
    ax.set_xticks(xs); ax.set_xticklabels([v[0] for v in G]); ax.set_ylabel("cm per Bakun unit")
    ax.set_title("(a) Wind-to-sea-level gain by period band", fontsize=8.5); ax.legend(fontsize=6.5, loc="upper left")
    bx.bar(xs, [v[2] for v in G], width=0.5, color=S.PURPLE)
    bx.set_xticks(xs); bx.set_xticklabels([v[0] for v in G]); bx.set_ylim(0, 1); bx.set_ylabel("Squared coherence")
    bx.set_title(f"(b) Coherence, {BASE[0]}–{BASE[1]}", fontsize=8.5)
    fig.subplots_adjust(bottom=0.15, left=0.09, right=0.98)
    S.save(fig, os.path.join(out, "fig_pathway_bands.png"))
    f3 = lambda v: f"{v:.3f}"
    return {"pb_g1": f3(G[0][1]), "pb_g2": f3(G[1][1]), "pb_g3": f3(G[2][1]),
            "pb_m1": f3(G[0][3]), "pb_m2": f3(G[1][3]), "pb_m3": f3(G[2][3]),
            "pb_c1": f"{G[0][2]:.2f}", "pb_c2": f"{G[1][2]:.2f}", "pb_c3": f"{G[2][2]:.2f}",
            "pb_tau2": t2, "pb_r2_1": int(round(100 * r2_1)), "pb_r2_2": int(round(100 * r2_2)),
            "pb_au1": f"{au1:.1f}", "pb_au2": f"{au2:.1f}", "pb_dau": f"{abs(au2 - au1):.1f}",
            "pw_ibfit_m": f"{ibf['MS']:.1f}".replace("-", "−"), "pw_ibfit_d": f"{ibf['D']:.1f}".replace("-", "−")}


def build(out):
    try:
        M = fig_pathway(out)
    except Exception as e:
        print(f"pathway: {type(e).__name__}: {e}")
        return {}
    try:
        df, fit = decompose()
        M.update(band_check(out, df, fit))
    except Exception as e:
        print(f"pathway bands: {type(e).__name__}: {e}")
    return M
