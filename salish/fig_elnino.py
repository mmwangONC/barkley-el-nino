"""Page 4 - the 2026-27 El Nino: climate indices, coastal sea-level propagation,
Juan de Fuca outflow, the estuary rule and the cross-strait sea-level slope."""
import os, re
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, matplotlib.dates as mdates
from scipy import stats
import lib, style as S

YEAR = 2026
CTW = [  # NOAA CO-OPS id, name, lat, lon (south to north along the coast)
    (9410170, "San Diego", 32.714, -117.174), (9410660, "Los Angeles", 33.720, -118.272),
    (9412110, "Port San Luis", 35.169, -120.754), (9414290, "San Francisco", 37.806, -122.465),
    (9418767, "Humboldt Bay", 40.767, -124.217), (9419750, "Crescent City", 41.745, -124.184),
    (9431647, "Port Orford", 42.739, -124.498), (9435380, "South Beach", 44.625, -124.043),
    (9440910, "Toke Point", 46.708, -123.967), (9443090, "Neah Bay", 48.368, -124.612)]
NEAH, FRIDAY, PORTANG = 9443090, 9449880, 9444090


# ------------------------------------------------------------------ helpers
def _year_table(path):
    """Parse 'year v1 .. v12' tables (PDO, PNA). Returns monthly Series."""
    vals = {}
    for line in open(path):
        p = line.split()
        if len(p) >= 2 and re.fullmatch(r"\d{4}", p[0]):
            for m, x in enumerate(p[1:13], 1):
                try:
                    x = float(x)
                except ValueError:
                    continue
                if abs(x) < 90:
                    vals[pd.Timestamp(int(p[0]), m, 1)] = x
    return pd.Series(vals).sort_index()


def oni():
    p = os.path.join(lib.DATA, "indices", "oni.ascii.txt")
    if not os.path.exists(p):
        return None
    seas = ["DJF", "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ"]
    v = {}
    for line in open(p):
        q = line.split()
        if len(q) == 4 and q[0] in seas:
            v[pd.Timestamp(int(q[1]), seas.index(q[0]) + 1, 1)] = float(q[3])
    return pd.Series(v).sort_index()


def index_series():
    out = {"ONI": oni()}
    for k, f in [("PDO", "pdo.ersst.v5.dat"), ("PNA", "pna.monthly.txt")]:
        p = os.path.join(lib.DATA, "indices", f)
        out[k] = _year_table(p) if os.path.exists(p) else None
    p = os.path.join(lib.DATA, "indices", "pdo.psl.csv")          # fallback: NOAA PSL ERSSTv5 PDO
    if out["PDO"] is None and os.path.exists(p):
        x = pd.read_csv(p, comment="#"); x.columns = ["date", "pdo"][: len(x.columns)]
        x = x[pd.to_numeric(x["pdo"], errors="coerce").abs() < 90]
        out["PDO"] = pd.Series(x["pdo"].astype(float).values, index=pd.to_datetime(x["date"])).sort_index()
    return out


def jdf_daily(kind="box"):
    return lib.subtidal_daily(lib.jdf_outflow_hourly(kind)["along"])


def last_day(s):
    return s.dropna().index.max()


# ------------------------------------------------------------------ E1 climate indices
def fig_indices(out):
    I = index_series()
    keys = [k for k in ("ONI", "PDO", "PNA") if I[k] is not None]
    fig, axs = plt.subplots(len(keys), 1, figsize=(7.2, 1.6 * len(keys)), sharex=True)
    axs = np.atleast_1d(axs)
    M = {}
    labels = {"ONI": "ONI (°C)", "PDO": "PDO", "PNA": "PNA"}
    for ax, k, L in zip(axs, keys, "abc"):
        s = I[k]["2012":]
        ax.fill_between(s.index, s.values, 0, where=s.values > 0, color=S.RED, alpha=0.75, step="mid", lw=0)
        ax.fill_between(s.index, s.values, 0, where=s.values < 0, color=S.BLUE, alpha=0.75, step="mid", lw=0)
        ax.axhline(0, color=S.GREY, lw=0.6)
        ax.axvspan(pd.Timestamp("2014-01-01"), pd.Timestamp("2016-06-30"), color=S.BAND, alpha=0.6, lw=0)
        ax.axvspan(pd.Timestamp("2026-01-01"), s.index.max() + pd.Timedelta(days=31), color="#fee08b", alpha=0.5, lw=0)
        if k == "ONI":
            for y in (0.5, -0.5, 2.0):
                ax.axhline(y, color=S.GREY, lw=0.5, ls=":")
        ax.set_ylabel(labels[k]); S.letter(ax, L)
        M[f"{k}_last"] = round(float(s.iloc[-1]), 2); M[f"{k}_last_month"] = s.index[-1].strftime("%b %Y")
        if k == "ONI":
            pk = s["2026":].idxmax(); M["ONI_peak_2026"] = round(float(s[pk]), 2); M["ONI_peak_2026_month"] = pk.strftime("%b %Y")
            pk15 = s["2015":"2016"].idxmax(); M["ONI_peak_2015"] = round(float(s[pk15]), 2); M["ONI_peak_2015_month"] = pk15.strftime("%b %Y")
        else:
            M[f"{k}_2026_mean"] = round(float(s[s.index.year == 2026].mean()), 2); M[f"{k}_2015_mean"] = round(float(s[s.index.year == 2015].mean()), 2)
    axs[0].set_title("Climate indices 2012–present: grey = 2014–16 Blob/El Niño, yellow = 2026")
    axs[0].text(pd.Timestamp("2014-03-01"), axs[0].get_ylim()[1] * 0.85, "2014–16", fontsize=7, color=S.GREY)
    S.save(fig, os.path.join(out, "fig_indices.png"))
    return M


# ------------------------------------------------------------------ E2 coastal-trapped propagation
def fig_ctw(out, base=(2014, 2025), t0="2026-07-01"):
    rows, names, dist = [], [], [0.0]
    for i, (sid, nm, la, lo) in enumerate(CTW):
        d = lib.nontidal_daily(sid)
        if d is None or d[str(YEAR)].dropna().empty:
            continue
        cl = lib.doy_clim(d, base, smooth=15)
        an = d[str(YEAR)] - lib.on_year(cl, YEAR)["mean"].reindex(d[str(YEAR)].index)
        rows.append(an.rolling(7, center=True, min_periods=4).mean().rename(nm)); names.append((nm, la, lo))
    if len(rows) < 4:
        return {}
    A = pd.concat(rows, axis=1)[t0:]
    # along-coast distance (great circle between successive gauges)
    R = 6371.0
    dd = [0.0]
    for (n1, la1, lo1), (n2, la2, lo2) in zip(names[:-1], names[1:]):
        p1, p2, dl = np.radians(la1), np.radians(la2), np.radians(lo2 - lo1)
        dd.append(dd[-1] + R * np.arccos(np.clip(np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(dl), -1, 1)))
    dd = np.array(dd)
    win = A["2026-09-01":]
    peak = win.idxmax()
    pdays = np.array([(peak[c] - pd.Timestamp("2026-09-01")).days for c in A.columns])
    lr = stats.linregress(dd, pdays)
    # one colour per gauge, shared by both panels; gauges numbered 1 (south) to n (north)
    cols = plt.get_cmap("tab10")(np.arange(len(A.columns)) % 10)
    fig = plt.figure(figsize=(7.6, 4.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[2.5, 0.08, 1.9], wspace=0.95, left=0.17, right=0.98, bottom=0.15, top=0.86)
    ax = fig.add_subplot(gs[0, 0]); cax = fig.add_subplot(gs[0, 1]); ax2 = fig.add_subplot(gs[0, 2])
    v = np.nanpercentile(np.abs(A.values), 98)
    pc = ax.pcolormesh(A.index, np.arange(len(A.columns)), A.T.values, cmap="RdBu_r", vmin=-v, vmax=v, shading="nearest")
    for k, c in enumerate(A.columns):
        ax.plot(peak[c], k, "o", ms=5, mfc=cols[k], mec="k", mew=0.6)
    ax.set_yticks(np.arange(len(A.columns)))
    ax.set_yticklabels([f"{c} ({k + 1})" for k, c in enumerate(A.columns)], fontsize=7)
    for k, tl in enumerate(ax.get_yticklabels()):
        tl.set_color(cols[k]); tl.set_fontweight("bold")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b")); ax.tick_params(axis="x", labelsize=7)
    cb = fig.colorbar(pc, cax=cax); cb.set_label("Anomaly (cm)", fontsize=7.5); cb.ax.tick_params(labelsize=6.5)
    ax.set_title(f"(a) 2026 non-tidal sea level minus the\n{base[0]}–{base[1]} same-day mean (7-day smoothed)", fontsize=8.5, loc="left")
    t_peak = pd.Timestamp("2026-09-01") + pd.to_timedelta(pdays, unit="D")
    xx = np.linspace(0, dd.max(), 10)
    ax2.plot(xx, pd.Timestamp("2026-09-01") + pd.to_timedelta(lr.intercept + lr.slope * xx, unit="D"), color=S.GREY, ls="--", lw=0.9,
             label=f"linear fit, r = {lr.rvalue:.2f}")
    seen = {}
    for k, c in enumerate(A.columns):
        ax2.plot(dd[k], t_peak[k], "o", ms=6, mfc=cols[k], mec="k", mew=0.6)
        n_same = seen.get(pdays[k], 0); seen[pdays[k]] = n_same + 1
        dy = 1.3 if n_same % 2 == 0 else -1.6                      # alternate labels above / below where peaks share a date
        ax2.annotate(str(k + 1), (dd[k], t_peak[k]), xytext=(0, 7 if dy > 0 else -11), textcoords="offset points",
                     ha="center", fontsize=7, color=cols[k], fontweight="bold")
    ax2.yaxis.set_major_formatter(mdates.DateFormatter("%-d %b")); ax2.tick_params(labelsize=7)
    lo_, hi_ = t_peak.min() - pd.Timedelta(days=3), t_peak.max() + pd.Timedelta(days=4)
    ax2.set_ylim(lo_, hi_)
    ax2.set_xlabel("Along-coast distance\nfrom San Diego (km)", fontsize=7.5); ax2.set_ylabel("Date of 2026 peak", fontsize=7.5)
    ax2.legend(fontsize=6.5, loc="lower right", frameon=False)
    ax2.set_title("(b) Date of each gauge's peak\n(numbers and colours as in a)", fontsize=8.5, loc="left")
    spd = 1 / lr.slope if lr.slope > 0 else np.nan
    S.save(fig, os.path.join(out, "fig_ctw.png"))
    nb = A["Neah Bay"] if "Neah Bay" in A else None
    return {"ctw_r": round(lr.rvalue, 2), "ctw_p": round(lr.pvalue, 4), "ctw_speed_kmd": round(spd, 0) if np.isfinite(spd) else None,
            "ctw_ndays_span": int(pdays.max() - pdays.min()), "ctw_n": len(A.columns),
            "ctw_neah_max_cm": round(float(nb.max()), 1) if nb is not None else None,
            "ctw_neah_max_date": nb.idxmax().strftime("%d %b") if nb is not None else None,
            "ctw_sd_max_cm": round(float(A.iloc[:, 0].max()), 1), "ctw_last": A.index.max().strftime("%d %b %Y")}


# ------------------------------------------------------------------ E3 Juan de Fuca outflow 2026
def fig_outflow(out):
    J = jdf_daily("box")
    cl = lib.doy_clim(J, lib.BASE_JDF)
    c26 = lib.on_year(cl, YEAR)
    s = J[str(YEAR)]
    end = last_day(s)
    fig, (a, b) = plt.subplots(2, 1, figsize=(7.2, 4.6), gridspec_kw=dict(height_ratios=[1.5, 1], hspace=0.45))
    a.fill_between(c26.index, c26["lo"], c26["hi"], color=S.BAND, lw=0, label="2020–25, 10–90 %")
    a.plot(c26.index, c26["mean"], color=S.CLIM, lw=1, ls="--", label="2020–25 mean")
    a.plot(s.index, s.values, color=S.RED, lw=1.3, label="2026")
    a.fill_between(s.index, s.values, 0, where=s.values < 0, color=S.RED, alpha=0.25, lw=0)
    a.axhline(0, color=S.GREY, lw=0.6)
    a.axvspan(pd.Timestamp("2026-09-01"), pd.Timestamp("2026-12-31"), color="#c6dbef", alpha=0.35, lw=0)
    a.set_xlim(pd.Timestamp("2026-01-01"), pd.Timestamp("2026-12-31"))
    a.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    a.set_ylabel("Subtidal surface outflow\n(cm/s, + seaward 288°T)")
    a.set_title(f"Central Juan de Fuca surface outflow, 2026 (to {end:%d %b}) against 2020–25")
    a.legend(loc="upper left", ncol=3); S.letter(a, "a")
    # monthly means by year
    mm = J.resample("MS").mean(); cnt = J.resample("MS").count()
    mm = mm.where(cnt >= 20)
    tab = pd.DataFrame({"y": mm.index.year, "m": mm.index.month, "v": mm.values}).dropna()
    for y, g in tab.groupby("y"):
        if y == YEAR:
            b.plot(g.m, g.v, "-o", color=S.RED, ms=4, lw=1.3, label="2026", zorder=5)
        elif lib.BASE_JDF[0] <= y <= lib.BASE_JDF[1]:
            b.plot(g.m + (y - 2022.5) * 0.06, g.v, "o", color="#9e9e9e", ms=2.5, label="2020–25 (each year)" if y == 2020 else None)
    base = tab[(tab.y >= lib.BASE_JDF[0]) & (tab.y <= lib.BASE_JDF[1])].groupby("m").v
    b.plot(base.mean().index, base.mean().values, color=S.CLIM, ls="--", lw=1, label="2020–25 mean")
    b.axhline(0, color=S.GREY, lw=0.6); b.set_xticks(range(1, 13)); b.set_xticklabels("JFMAMJJASOND")
    b.set_ylabel("Monthly mean (cm/s)"); b.legend(loc="upper left", ncol=3); S.letter(b, "b")
    b.set_title("Monthly means (months with ≥20 days)")
    S.save(fig, os.path.join(out, "fig_jdf_outflow_2026.png"))
    # metrics
    def per(a_, b_, y):
        x = J[f"{y}-{a_}":f"{y}-{b_}"]
        return x
    son = {y: J[f"{y}-09-01":f"{y}-11-30"].mean() for y in range(2020, YEAR + 1)}
    nov = {y: J[f"{y}-11-01":f"{y}-11-30"].mean() for y in range(2020, YEAR + 1)}
    rev = {y: int((J[f"{y}-09-01":f"{y}-12-17"] < 0).sum()) for y in range(2020, YEAR + 1)}
    base_son = np.mean([son[y] for y in range(2020, 2026)])
    rank = sorted(nov.values()).index(nov[YEAR]) + 1
    return {"out_end": end.strftime("%d %b %Y"), "out_son_2026": round(son[YEAR], 1), "out_son_base": round(base_son, 1),
            "out_son_range": f"{min(son[y] for y in range(2020,2026)):.1f} to {max(son[y] for y in range(2020,2026)):.1f}",
            "out_nov_2026": round(nov[YEAR], 1), "out_nov_rank": rank, "out_nov_n": len(nov),
            "out_nov_base": f"{min(nov[y] for y in range(2020,2026)):.1f} to {max(nov[y] for y in range(2020,2026)):.1f}",
            "out_rev_2026": rev[YEAR], "out_rev_base": f"{min(rev[y] for y in range(2020,2026))} to {max(rev[y] for y in range(2020,2026))}",
            "out_rev_days_2026_total": int((J[str(YEAR)] < 0).sum()), "out_ndays_2026": int(J[str(YEAR)].notna().sum()),
            "out_mean_all": round(J.mean(), 1)}


# ------------------------------------------------------------------ E4 the evidence figure
def fig_evidence(out, w0="2026-10-25"):
    A = jdf_daily("A")
    nb = lib.nontidal_daily(NEAH)
    X = lib.sealevel(NEAH)
    trange = (X["pred_m"].resample("D").max() - X["pred_m"].resample("D").min())
    W = lib.ndbc("46087")
    to = np.radians((W["WDIR"] + 180) % 360)
    vn = (W["WSPD"] * np.cos(to)).resample("h").mean()        # northward wind (+ = downwelling-favourable)
    wind = lib.daily(lib.godin(vn))
    w1 = min(last_day(A[str(YEAR)]), last_day(nb[str(YEAR)]))
    t = pd.date_range(w0, w1, freq="D")
    def env(s):
        M = []
        for y in range(2020, 2026):
            tt = t - pd.DateOffset(years=YEAR - y)
            M.append(s.reindex(tt).values)
        M = np.array(M)
        return np.nanpercentile(M, 10, axis=0), np.nanpercentile(M, 90, axis=0)
    slo, shi = env(nb); olo, ohi = env(A)
    fig = plt.figure(figsize=(7.2, 4.6))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.35, 1], hspace=0.5, wspace=0.42)
    a = fig.add_subplot(gs[0, 0]); b = fig.add_subplot(gs[1, 0], sharex=a); c = fig.add_subplot(gs[2, 0], sharex=a)
    d = fig.add_subplot(gs[:, 1])
    a.fill_between(t, slo, shi, color=S.BAND, lw=0); a.plot(t, nb.reindex(t), color=S.GREEN, lw=1.5)
    a.axhline(0, color=S.GREY, lw=0.6); a.set_ylabel("Neah Bay\nnon-tidal (cm)")
    a.set_title("(a) Sea level at the mouth (grey: 2020–25 range)"); plt.setp(a.get_xticklabels(), visible=False)
    wv = wind.reindex(t)
    b.fill_between(t, wv, 0, where=wv > 0, color=S.ORANGE, alpha=0.35, lw=0); b.plot(t, wv, color=S.ORANGE, lw=1.2)
    b.axhline(0, color=S.GREY, lw=0.6); b.set_ylabel("46087 northward\nwind (m/s)")
    br = b.twinx(); br.bar(t, trange.reindex(t), width=0.6, color=S.PURPLE, alpha=0.25)
    br.set_ylabel("Tidal range (m)", color=S.PURPLE); br.tick_params(axis="y", colors=S.PURPLE); br.spines["right"].set_visible(True)
    b.set_title("(b) Downwelling wind (+) and daily tidal range"); plt.setp(b.get_xticklabels(), visible=False)
    ov = A.reindex(t)
    c.fill_between(t, olo, ohi, color=S.BAND, lw=0); c.plot(t, ov, color=S.BLUE, lw=1.5)
    c.fill_between(t, ov, 0, where=ov < 0, color=S.RED, alpha=0.25, lw=0); c.axhline(0, color=S.GREY, lw=0.6)
    c.set_ylabel("Surface outflow\n(cm/s, + seaward)"); c.set_title("(c) HF-radar subtidal surface outflow")
    c.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0, interval=2)); c.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    # d: November means, fit on 2020-25
    xs = {y: nb[f"{y}-11-01":f"{y}-11-30"].mean() for y in range(2020, YEAR + 1)}
    ys = {y: A[f"{y}-11-01":f"{y}-11-30"].mean() for y in range(2020, YEAR + 1)}
    yy = [y for y in range(2020, 2026) if np.isfinite(xs[y]) and np.isfinite(ys[y])]
    fit = stats.linregress([xs[y] for y in yy], [ys[y] for y in yy])
    xr = np.linspace(min(xs.values()) - 3, max(xs.values()) + 3, 50)
    d.plot(xr, fit.intercept + fit.slope * xr, color=S.GREY, ls="--", lw=1)
    for y in yy:
        d.plot(xs[y], ys[y], "o", color=S.BLUE, ms=5); d.annotate(str(y), (xs[y], ys[y]), xytext=(4, 3), textcoords="offset points", fontsize=7)
    pred = fit.intercept + fit.slope * xs[YEAR]
    d.plot(xs[YEAR], ys[YEAR], "D", color=S.RED, ms=6)
    d.annotate("2026\n(not in fit)", (xs[YEAR], ys[YEAR]), xytext=(-6, 8), textcoords="offset points", ha="right", fontsize=7, color=S.RED)
    d.annotate("", xy=(xs[YEAR], ys[YEAR]), xytext=(xs[YEAR], pred), arrowprops=dict(arrowstyle="<->", color=S.RED, lw=0.9))
    d.axhline(0, color=S.GREY, lw=0.6)
    d.set_xlabel("November mean non-tidal sea level, Neah Bay (cm)"); d.set_ylabel("November mean surface outflow (cm/s)")
    d.set_title(f"(d) November means; line fitted to 2020–25\nr = {fit.rvalue:.2f}, n = {len(yy)}")
    fig.suptitle(f"Juan de Fuca under El Niño, {pd.Timestamp(w0):%d %b} – {w1:%d %b %Y}", x=0.02, ha="left", fontsize=9.5, fontweight="bold")
    S.save(fig, os.path.join(out, "fig_jfcs_elnino_evidence.png"))
    return {"ev_end": w1.strftime("%d %b %Y"), "ev_r": round(fit.rvalue, 2), "ev_n": len(yy), "ev_slope": round(fit.slope, 2),
            "ev_nov_surge_2026": round(xs[YEAR], 1), "ev_nov_surge_maxbase": round(max(xs[y] for y in yy), 1),
            "ev_nov_out_2026": round(ys[YEAR], 1), "ev_pred_2026": round(pred, 1), "ev_resid_2026": round(ys[YEAR] - pred, 1),
            "ev_surge_peak": round(float(nb.reindex(t).max()), 1), "ev_surge_peak_date": nb.reindex(t).idxmax().strftime("%d %b"),
            "ev_out_min": round(float(ov.min()), 1), "ev_out_min_date": ov.idxmin().strftime("%d %b"),
            "ev_rev_days": int((ov < 0).sum()), "ev_ndays": int(ov.notna().sum())}


# ------------------------------------------------------------------ E5 cross-strait slope (geostrophy) and the estuary rule
def fig_crossstrait(out):
    J = jdf_daily("box")
    fh, pa, nb = lib.nontidal_daily(FRIDAY), lib.nontidal_daily(PORTANG), lib.nontidal_daily(NEAH)
    dx = (fh - pa)
    df = pd.concat([J.rename("out"), dx.rename("dx"), nb.rename("nb")], axis=1)["2020-03":]
    ok = df[["out", "dx"]].dropna()
    r = ok.corr().iloc[0, 1]
    r15 = df[["out", "dx"]].rolling(15, center=True, min_periods=10).mean().dropna().corr().iloc[0, 1]
    rm = df[["out", "dx"]].resample("MS").mean().dropna().corr().iloc[0, 1]
    seas = {}
    for y in range(2020, YEAR + 1):
        w = df[f"{y}-09-01":f"{y}-11-30"]
        seas[y] = (w["out"].mean(), w["nb"].mean(), w["dx"].mean())
    fig = plt.figure(figsize=(7.2, 4.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=0.5, wspace=0.32)
    a = fig.add_subplot(gs[0, :])
    m = df.rolling(15, center=True, min_periods=8).mean()
    a.plot(m.index, m["out"], color=S.BLUE, lw=1, label="surface outflow (cm/s)")
    ar = a.twinx(); ar.plot(m.index, m["dx"], color=S.PURPLE, lw=1, label="Friday Harbor − Port Angeles (cm)")
    ar.spines["right"].set_visible(True); ar.set_ylabel("Cross-strait\ndifference (cm)", color=S.PURPLE); ar.tick_params(axis="y", colors=S.PURPLE)
    a.set_ylabel("Outflow (cm/s)", color=S.BLUE); a.tick_params(axis="y", colors=S.BLUE)
    a.set_title(f"(a) Outflow and cross-strait sea-level difference, 15-day means (daily r = {r:.2f}, n = {len(ok)} days)")
    for k, (ax, i, lab) in enumerate([(fig.add_subplot(gs[1, 0]), 1, "Neah Bay non-tidal sea level (cm)"),
                                      (fig.add_subplot(gs[1, 1]), 2, "Friday Harbor − Port Angeles (cm)")]):
        yy = [y for y in range(2020, YEAR) if np.all(np.isfinite(seas[y]))]
        xv = np.array([seas[y][i] for y in yy]); yv = np.array([seas[y][0] for y in yy])
        f = stats.linregress(xv, yv)
        xr_ = np.linspace(min(xv.min(), seas[YEAR][i]) - 1, max(xv.max(), seas[YEAR][i]) + 1, 20)
        ax.plot(xr_, f.intercept + f.slope * xr_, ls="--", color=S.GREY, lw=1)
        for y, xx_, yy_ in zip(yy, xv, yv):
            ax.plot(xx_, yy_, "o", color=S.BLUE, ms=4.5); ax.annotate(str(y), (xx_, yy_), xytext=(3, 3), textcoords="offset points", fontsize=6.5)
        ax.plot(seas[YEAR][i], seas[YEAR][0], "D", color=S.RED, ms=6)
        ax.annotate("2026", (seas[YEAR][i], seas[YEAR][0]), xytext=(4, -10), textcoords="offset points", color=S.RED, fontsize=7)
        ax.set_xlabel(lab); ax.set_ylabel("Sep–Nov mean outflow (cm/s)" if k == 0 else "")
        ax.set_title(f"({'bc'[k]}) Autumn means; fit 2020–25: r = {f.rvalue:.2f}")
        seas[f"fit{i}"] = f
    S.save(fig, os.path.join(out, "fig_crossstrait.png"))
    f1, f2 = seas["fit1"], seas["fit2"]
    base_nb = [seas[y][1] for y in range(2020, YEAR)]; base_dx = [seas[y][2] for y in range(2020, YEAR)]
    return {"cs_r15": round(r15, 2), "cs_rm": round(rm, 2), "cs_r_daily": round(r, 2), "cs_ndays": len(ok), "cs_r_nb": round(f1.rvalue, 2), "cs_r_dx": round(f2.rvalue, 2),
            "cs_nb_2026": round(seas[YEAR][1], 1), "cs_nb_base": f"{min(base_nb):.1f} to {max(base_nb):.1f}",
            "cs_dx_2026": round(seas[YEAR][2], 1), "cs_dx_base": f"{min(base_dx):.1f} to {max(base_dx):.1f}",
            "cs_dx_where": ("inside" if min(base_dx) <= seas[YEAR][2] <= max(base_dx) else
                            ("just below" if min(base_dx) - seas[YEAR][2] < 0.25 * (max(base_dx) - min(base_dx)) else "well below")
                            if seas[YEAR][2] < min(base_dx) else
                            ("just above" if seas[YEAR][2] - max(base_dx) < 0.25 * (max(base_dx) - min(base_dx)) else "well above")),
            "cs_out_2026": round(seas[YEAR][0], 1),
            "cs_pred_nb": round(f1.intercept + f1.slope * seas[YEAR][1], 1), "cs_pred_dx": round(f2.intercept + f2.slope * seas[YEAR][2], 1)}


def _pca_fit(x, y):
    """Principal-axis (total least squares) slope of y on x and Pearson r; both series carry error."""
    c = np.cov(x, y)
    w, v = np.linalg.eigh(c)
    vv = v[:, np.argmax(w)]
    return vv[1] / vv[0], float(np.corrcoef(x, y)[0, 1])


def fig_crossstrait_monthly(out, min_days=20):
    """Fig. 4.5b - monthly geostrophic test after Ebuchi et al. (2024, J. Oceanogr., Soya Strait HF radar).
    Outflow: JFCS box (Fig. 4.3). Sea-level difference: Friday Harbor - Port Angeles OBSERVED water level, Godin-filtered
    (not observed - predicted: NOAA predictions contain the annual and semi-annual tides Sa/Ssa, which would remove the seasonal
    cycle from sea level but not from the current). Months with >= min_days valid days in both series."""
    J = jdf_daily("box")
    F, P = lib.sealevel(FRIDAY), lib.sealevel(PORTANG)
    dx = lib.daily(lib.godin((F["wl_m"] - P["wl_m"]) * 100))
    df = pd.concat([J.rename("u"), dx.rename("dx")], axis=1, sort=True)["2020-03":]
    n = df.resample("MS").count()
    m = df.resample("MS").mean()[(n["u"] >= min_days) & (n["dx"] >= min_days)]
    m["dx"] -= m["dx"].mean()                      # datum offset between the gauges is arbitrary
    a = m - m.groupby(m.index.month).transform("mean")
    win = m.index.month.isin([11, 12, 1, 2, 3, 4])
    # geostrophic expectation: U = g * d(eta) / (f * L), L = gauge separation across the strait axis
    lat = np.radians(48.33)
    dn = (48.545 - 48.125) * 111.2; de = (-123.010 + 123.440) * 111.2 * np.cos(lat)   # Friday Harbor - Port Angeles, km
    L = dn * np.cos(np.radians(lib.JDF_AXIS - 270)) + de * np.sin(np.radians(lib.JDF_AXIS - 270))
    geo = 9.81 / (2 * 7.292e-5 * np.sin(lat) * L * 1e3)                               # (m/s per m) = (cm/s per cm)
    R = {}
    for lab, d in (("t", m), ("a", a)):
        for s, k in (("all", np.ones(len(d), bool)), ("win", win), ("sum", ~win)):
            R[lab + s] = _pca_fit(d["dx"].values[k], d["u"].values[k]) + (int(k.sum()),)
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.6), gridspec_kw=dict(wspace=0.42, width_ratios=[1, 1, 1.05]))
    fig.subplots_adjust(bottom=0.25)
    for ax, d, lab, ttl in ((axs[0], m, "t", "(a) Monthly means"), (axs[1], a, "a", "(b) Monthly anomalies")):
        for k, c, nm in ((win, S.BLUE, "Nov–Apr"), (~win, S.ORANGE, "May–Oct")):
            ax.plot(d["dx"][k], d["u"][k], "o", ms=3.2, color=c, alpha=0.8, label=nm)
        y26 = d.index.year == YEAR
        ax.plot(d["dx"][y26], d["u"][y26], "D", ms=4.5, mfc="none", mec=S.RED, label=str(YEAR))
        xr_ = np.linspace(d["dx"].min(), d["dx"].max(), 10)
        sl, r, nn = R[lab + "all"]
        ax.plot(xr_, d["u"].mean() + sl * (xr_ - d["dx"].mean()), color=S.GREY, lw=1.1, label="principal axis")
        ax.plot(xr_, d["u"].mean() + geo * (xr_ - d["dx"].mean()), color=S.GREY, lw=1, ls=":", label="geostrophic")
        ax.set_title(f"{ttl}\nr = {r:.2f}, slope {sl:.1f}, n = {nn}", fontsize=8)
        ax.set_xlabel("FH − PA sea level (cm)"); ax.set_ylabel("Outflow (cm/s)" if lab == "t" else "")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h[:3] + [h[3], h[4]], l[:3] + ["principal-axis fit", f"geostrophic, {geo:.1f} cm/s per cm"], fontsize=6.5, frameon=False,
               loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.0))
    c = m.groupby(m.index.month).mean()
    ax = axs[2]
    ax.plot(c.index, c["u"], "-o", ms=3, color=S.BLUE, label="outflow (cm/s)")
    ar = ax.twinx(); ar.plot(c.index, c["dx"], "-s", ms=3, color=S.PURPLE)
    ar.spines["right"].set_visible(True); ar.set_ylabel("Sea-level difference (cm)", color=S.PURPLE); ar.tick_params(axis="y", colors=S.PURPLE)
    ax.set_ylabel("Outflow (cm/s)", color=S.BLUE); ax.tick_params(axis="y", colors=S.BLUE)
    ax.set_xticks(range(1, 13)); ax.set_xticklabels("JFMAMJJASOND"); ax.set_title("(c) Mean seasonal cycle", fontsize=8)
    S.save(fig, os.path.join(out, "fig_crossstrait_monthly.png"))
    f2 = lambda v: f"{v:.2f}"
    return {"csm_n": len(m), "csm_first": m.index.min().strftime("%b %Y"), "csm_last": m.index.max().strftime("%b %Y"),
            "csm_n2026": int((m.index.year == YEAR).sum()), "csm_geo": f"{geo:.1f}", "csm_L": f"{L:.0f}",
            # expectation over the width of water that carries the flow (22 km section of Fig. 4.4c to ~30 km), not the gauge separation
            "csm_geoW": f"{geo * L / 30:.1f}–{geo * L / 22:.1f}",
            "csm_tall_xW": f"{R['tall'][0] / (geo * L / 22):.1f}–{R['tall'][0] / (geo * L / 30):.1f}",
            "csm_aall_xW": f"{R['aall'][0] / (geo * L / 22):.1f}–{R['aall'][0] / (geo * L / 30):.1f}",
            "csm_tall_xL": f"{R['tall'][0] / geo:.1f}", "csm_aall_xL": f"{R['aall'][0] / geo:.1f}",
            **{f"csm_{k}_r": f2(v[1]) for k, v in R.items()}, **{f"csm_{k}_s": f"{v[0]:.1f}" for k, v in R.items()},
            **{f"csm_{k}_n": v[2] for k, v in R.items()}}


# ------------------------------------------------------------------ E5c frequency-domain admittance (Cummins 2025)
def fig_admittance(out, Nb=800, NW=4, K=7):
    """Admittance of the cross-strait sea-level difference (Friday Harbor - Port Angeles, observed water level, Godin, daily)
    to the seaward surface transport across the central JFCS section (Fig. 4.4c), after Cummins (2025):
    H(w) = S_eta,T / S_T,T from multitaper spectra (NW=4, K=7) of detrended, non-overlapping 800-day blocks in which radar gaps
    of up to 7 days are filled linearly. Geostrophy across the whole flowing width gives |H| = f/g and zero phase (here the
    outflow and the sea-level difference are both positive in the geostrophic sense)."""
    from scipy.signal.windows import dpss
    from scipy import signal
    import fig_events
    Q, L, _ = fig_events.jdf_section_daily()
    F, P = lib.sealevel(FRIDAY), lib.sealevel(PORTANG)
    dx = lib.daily(lib.godin(F["wl_m"] - P["wl_m"]))                                     # m
    df = pd.concat([Q.rename("T"), dx.rename("d")], axis=1)
    df = df[df["T"].first_valid_index():].asfreq("D")
    fl = df.interpolate(limit=7, limit_area="inside")
    ok = fl.notna().all(axis=1)
    g = (ok != ok.shift()).cumsum()
    blocks = []
    for _, z in fl[ok].groupby(g[ok]):
        for s in range(0, len(z) - Nb + 1, Nb):
            blocks.append(z.iloc[s:s + Nb])
    if not blocks:
        raise ValueError("no continuous block long enough")
    tp = dpss(Nb, NW, K)
    fr = np.fft.rfftfreq(Nb, 1.0)
    Sxx = Syy = Sxy = 0
    for b in blocks:
        X = np.fft.rfft(tp * signal.detrend(b["T"].values), axis=1)
        Y = np.fft.rfft(tp * signal.detrend(b["d"].values), axis=1)
        Sxx = Sxx + (np.abs(X) ** 2).sum(0); Syy = Syy + (np.abs(Y) ** 2).sum(0); Sxy = Sxy + (Y * np.conj(X)).sum(0)
    fg = 2 * 7.292e-5 * np.sin(np.radians(48.33)) / 9.81
    dof = len(blocks) * K
    thr = 1 - 0.01 ** (1 / (dof - 1))                    # 99 % level of squared coherence
    m = fr > 0
    per = 1 / fr[m]; coh2 = (np.abs(Sxy) ** 2 / (Sxx * Syy))[m]; H = (Sxy / Sxx)[m]

    def band(lo, hi):
        k = (per > lo) & (per <= hi)
        h = Sxy[m][k].sum() / Sxx[m][k].sum()
        c = np.abs(Sxy[m][k].sum()) ** 2 / (Sxx[m][k].sum() * Syy[m][k].sum())
        return abs(h) / fg, np.degrees(np.angle(h)), c
    bands = {"lo": band(50, Nb), "mid": band(20, 50), "syn": band(10, 20), "wk": band(2, 10)}
    # daily lagged correlation over all valid days (seasonal cycle kept, as in Cummins 2025)
    lagr = {}
    for k in range(-5, 6):
        z = pd.concat([df["T"], df["d"].shift(-k)], axis=1).dropna()
        lagr[k] = z.corr().iloc[0, 1]
    kbest = max(lagr, key=lagr.get)

    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.9), gridspec_kw=dict(wspace=0.42))
    sel = per <= 400
    a = axs[0]
    a.semilogx(per[sel], coh2[sel], color=S.BLUE, lw=1.1); a.axhline(thr, color=S.GREY, ls=":", lw=0.9)
    a.set_ylim(0, 1); a.set_ylabel("Squared coherence"); a.set_title("(a) Coherence", fontsize=8.5)
    a.text(390, thr - 0.07, "99 %", fontsize=6.5, color=S.GREY, ha="right")
    b = axs[1]
    b.semilogx(per[sel], np.abs(H[sel]) / fg, color=S.RED, lw=1.1); b.axhline(1, color=S.GREY, ls=":", lw=0.9)
    b.set_ylabel("|H| / (f/g)"); b.set_title("(b) Gain, geostrophic = 1", fontsize=8.5); b.set_ylim(0, 1.6)
    c = axs[2]
    c.semilogx(per[sel], np.degrees(np.angle(H[sel])), ".", ms=2.5, color=S.PURPLE); c.axhline(0, color=S.GREY, ls=":", lw=0.9)
    c.set_ylim(-180, 180); c.set_yticks([-180, -90, 0, 90, 180]); c.set_ylabel("Phase (°)"); c.set_title("(c) Phase, geostrophic = 0°", fontsize=8.5)
    for ax in axs:
        ax.set_xlabel("Period (days)"); ax.axvline(50, color=S.BAND, lw=3, zorder=0)
        ax.set_xticks([2, 5, 10, 20, 50, 100, 300]); ax.set_xticklabels(["2", "5", "10", "20", "50", "100", "300"], fontsize=7)
    fig.subplots_adjust(bottom=0.2, left=0.08, right=0.98)
    S.save(fig, os.path.join(out, "fig_admittance.png"))
    f2 = lambda v: f"{v:.2f}"
    return {"adm_L": f"{L:.0f}", "adm_nblk": len(blocks), "adm_nb": Nb, "adm_dof": dof, "adm_thr": f2(thr),
            "adm_blocks": "; ".join(f"{b.index[0]:%b %Y}–{b.index[-1]:%b %Y}" for b in blocks),
            **{f"adm_{k}_ratio": f2(v[0]) for k, v in bands.items()}, **{f"adm_{k}_ph": f"{v[1]:.0f}".replace("-", "−") for k, v in bands.items()},
            **{f"adm_{k}_coh": f2(v[2]) for k, v in bands.items()},
            "adm_lag": kbest, "adm_lag_r": f2(lagr[kbest]), "adm_lag0_r": f2(lagr[0]), "adm_ndays": int(df.dropna().shape[0])}


def build(out):
    M = {}
    for f in (fig_indices, fig_ctw, fig_outflow, fig_evidence, fig_crossstrait, fig_crossstrait_monthly, fig_crossstrait_long, fig_admittance):
        try:
            M.update(f(out))
        except Exception as e:
            print(f"elnino {f.__name__}: {type(e).__name__}: {e}")
    return M


# ------------------------------------------------------------------ E6 cross-strait slope back to 1980
def fig_crossstrait_long(out):
    def mon(sid):
        p = os.path.join(lib.DATA, "sealevel_monthly", f"{sid}.csv")
        x = pd.read_csv(p, parse_dates=["month"]).set_index("month")["msl_m"].astype(float) * 100
        return x
    fh, pa, nb = mon(FRIDAY), mon(PORTANG), mon(NEAH)
    def anom(s):
        b = s["1980":"2025"]
        c = b.groupby(b.index.month).mean()
        return s - c.reindex(s.index.month).values
    dx, nba = anom(fh - pa), anom(nb)
    events = {"1982": "1982-83", "1997": "1997-98", "2015": "2015-16", str(YEAR): f"{YEAR}-27"}
    fig, (a, b) = plt.subplots(2, 1, figsize=(7.2, 4.4), sharex=True, gridspec_kw=dict(hspace=0.3))
    a.plot(nba.index, nba.rolling(3, center=True).mean(), color=S.GREEN, lw=0.8)
    b.plot(dx.index, dx.rolling(3, center=True).mean(), color=S.PURPLE, lw=0.8)
    M = {}
    for y, lab in events.items():
        w0, w1 = f"{y}-09-01", f"{y}-11-30"
        for ax, s in ((a, nba), (b, dx)):
            seg = s[w0:w1]
            ax.plot(seg.index, seg.values, color=S.RED, lw=2.2)
        a.annotate(lab, (pd.Timestamp(w0), float(nba[w0:w1].max())), xytext=(0, 4), textcoords="offset points", fontsize=6.5, color=S.RED, ha="center")
        M[f"csl_nb_{y}"] = round(float(nba[w0:w1].mean()), 1); M[f"csl_dx_{y}"] = round(float(dx[w0:w1].mean()), 1)
    for ax in (a, b):
        ax.axhline(0, color=S.GREY, lw=0.6)
    a.set_ylabel("Neah Bay anomaly (cm)"); b.set_ylabel("Friday Harbor − Port Angeles\nanomaly (cm)")
    a.set_title("(a) Monthly sea level at the mouth (3-month mean); red: Sep–Nov of strong El Niño years")
    b.set_title("(b) Cross-strait sea-level difference, same months")
    S.letter(a, "a"); S.letter(b, "b")
    S.save(fig, os.path.join(out, "fig_crossstrait_long.png"))
    M["csl_nb_sd"] = round(float(nba["1980":"2025"].std()), 1); M["csl_dx_sd"] = round(float(dx["1980":"2025"].std()), 1)
    M["csl_start"] = dx.dropna().index.min().strftime("%Y")
    return M
