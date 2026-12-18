"""Page 5 - deep Strait of Georgia, renewal and oxygen; upwelling (Bakun) and the 2027 renewal watch."""
import os
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, matplotlib.dates as mdates
from scipy import stats
import lib, style as S

YEAR = 2026
SITES = [("SCVIP", "Central SoG, ~300 m"), ("SEVIP", "East SoG, ~170 m")]


def deep(site):
    """Daily T, S, sigma-theta, O2 with QC: range gates; CTD days dropped where the CTD and the
    oxygen-sensor temperatures differ by > 0.2 C (a known 2008-10 SCVIP offset)."""
    C = lib.scalar(site, "CTD"); O = lib.scalar(site, "OXYSENSOR")
    d = pd.DataFrame({"T": C["temperature[C]"], "S": C["salinity[psu]"], "sig": C["sigma_theta[kg/m3]"]}).resample("D").mean()
    o = pd.DataFrame({"O2": O["oxygen_corrected[ml/l]"], "To": O["temperature[C]"]}).resample("D").mean()
    d = d.join(o, how="outer")
    d.loc[~d["T"].between(6, 13), ["T", "sig"]] = np.nan
    d.loc[~d["S"].between(28, 34), ["S", "sig"]] = np.nan
    d.loc[~d["O2"].between(0.2, 8), "O2"] = np.nan
    bad = (d["T"] - d["To"]).abs() > 0.2
    d.loc[bad, ["T", "S", "sig"]] = np.nan
    return d, int(bad.sum())


def fig_deep_2026(out):
    xd = pd.date_range(f"{YEAR}-01-01", f"{YEAR}-12-31")
    fig, axs = plt.subplots(3, 2, figsize=(7.2, 6.4), sharex=True, gridspec_kw=dict(hspace=0.2, wspace=0.3))
    lab = {"T": "Temperature (°C)", "sig": "σθ (kg/m³, lighter up)", "O2": "Oxygen (mL/L)"}
    M = {}
    for j, (site, dep) in enumerate(SITES):
        X, nbad = deep(site)
        M[f"{site}_qc_days"] = nbad
        for i, v in enumerate(["T", "sig", "O2"]):
            ax = axs[i, j]; s = X[v]
            y0 = 2017 if (site == "SEVIP" and v == "O2") else lib.BASE_DEEP[0]
            c = lib.on_year(lib.doy_clim(s, (y0, lib.BASE_DEEP[1]), smooth=15), YEAR)
            ax.fill_between(xd, c["lo"], c["hi"], color=S.BAND, lw=0, label=f"{lib.BASE_DEEP[0]}–2025 10–90 %")
            ax.plot(xd, c["mean"], color=S.CLIM, lw=1, label=f"{lib.BASE_DEEP[0]}–2025 mean")
            s16 = s["2016"].copy(); s16.index = s16.index + pd.DateOffset(years=10)
            ax.plot(s16.index, s16.values, color=S.BLUE, lw=0.9, ls="--", label="2016 (after the 2015 El Niño)")
            s26 = s[str(YEAR)]
            ax.plot(s26.index, s26.values, color=S.RED, lw=1.5, label=str(YEAR))
            if v == "sig":
                ax.invert_yaxis()
            if j == 0:
                ax.set_ylabel(lab[v])
            if i == 0:
                ax.set_title(f"{site} ({dep})")
            an = (s26 - c["mean"].reindex(s26.index)).dropna()
            above = (s26 > c["hi"].reindex(s26.index)).sum(); below = (s26 < c["lo"].reindex(s26.index)).sum()
            M[f"{site}_{v}_last"] = round(float(s26.dropna().iloc[-1]), 3 if v == "sig" else 2) if s26.notna().any() else None
            M[f"{site}_{v}_lastdate"] = s26.dropna().index.max().strftime("%d %b %Y") if s26.notna().any() else None
            M[f"{site}_{v}_anom_mean"] = round(float(an.mean()), 2)
            M[f"{site}_{v}_above90"] = int(above); M[f"{site}_{v}_below10"] = int(below); M[f"{site}_{v}_n"] = int(an.size)
            if v == "T":
                pre = s[: f"{YEAR - 1}-12-31"]
                M[f"{site}_T_max2026"] = round(float(s26.max()), 2); M[f"{site}_T_max2026_date"] = s26.idxmax().strftime("%d %b")
                M[f"{site}_T_prevmax"] = round(float(pre.max()), 2); M[f"{site}_T_prevmax_date"] = pre.idxmax().strftime("%d %b %Y")
    axs[2, 1].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    for ax, L in zip(axs.ravel(), "abcdef"):
        S.letter(ax, L, dx=-0.15)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", ncol=4, bbox_to_anchor=(0.06, 0.965))
    fig.subplots_adjust(top=0.9)
    S.save(fig, os.path.join(out, "fig_sog_deep_2026.png"))
    return M


def renewal_events(sig, q=0.9):
    """Ayranci & Dashtgard-style detector: top-10 % rate of increase of 7-day-smoothed sigma-theta over 14 days."""
    sm = sig.rolling(7, center=True, min_periods=5).mean()
    rate = sm.diff(14)
    thr = rate.quantile(q)
    flag = rate > thr
    ev, cur = [], None
    for t, f in flag.items():
        if f:
            if cur is None or (t - cur[-1]).days > 14:
                cur = [t]; ev.append(cur)
            else:
                cur.append(t)
    return [rate[e[0]:e[-1]].idxmax() for e in ev]


def fig_deep_record(out):
    X, _ = deep("SCVIP")
    ev = renewal_events(X["sig"])
    fig, axs = plt.subplots(4, 1, figsize=(7.2, 6.2), sharex=True, gridspec_kw=dict(hspace=0.25))
    lab = [("T", "Temperature (°C)"), ("S", "Salinity (PSU)"), ("sig", "σθ (kg/m³)"), ("O2", "Oxygen (mL/L)")]
    M = {}
    for ax, (v, L), letter in zip(axs, lab, "abcd"):
        s = X[v]
        ax.plot(s.index, s, color=S.GREY, lw=0.5)
        ax.plot(s.rolling(91, center=True, min_periods=45).mean(), color="k", lw=1)
        for e in ev:
            ax.axvline(e, color=S.BLUE, lw=0.4, alpha=0.5)
        ax.axvspan(pd.Timestamp(f"{YEAR}-01-01"), s.index.max(), color="#fee08b", alpha=0.5, lw=0)
        ax.set_ylabel(L); S.letter(ax, letter, dx=-0.06)
        y = s.dropna(); x = (y.index - y.index[0]).days / 3652.5
        f = stats.linregress(x, y.values)
        M[f"rec_{v}_trend_dec"] = round(f.slope, 3)
    # annual oxygen minima
    o = X["O2"].dropna()
    mins = o.groupby(o.index.year).agg(["min", "idxmin", "count"])
    mins = mins[mins["count"] > 300]
    axs[3].plot(list(mins["idxmin"]), mins["min"], "o", color=S.RED, ms=3.5, label="annual minimum")
    axs[3].axhline(1.4, color=S.RED, ls=":", lw=0.9); axs[3].text(o.index[30], 1.45, "1.4 mL/L", color=S.RED, fontsize=6.5)
    yrs = [y for y in mins.index if y <= YEAR - 1]
    fm = stats.linregress(yrs, mins.loc[yrs, "min"])
    axs[3].legend(loc="upper right")
    axs[0].set_title("Strait of Georgia Central (SCVIP, ~300 m): daily values (grey), 91-day mean (black), detected renewal pulses (blue)")
    S.save(fig, os.path.join(out, "fig_deep_record.png"))
    evy = pd.Series(1, index=pd.DatetimeIndex(ev)).groupby(lambda t: t.year).sum()
    evm = pd.Series(1, index=pd.DatetimeIndex(ev)).groupby(lambda t: t.month).sum()
    M.update(rec_nev=len(ev), rec_ev_peryear=round(len(ev) / (X["sig"].dropna().index.year.nunique()), 1),
             rec_ev_2026=int(evy.get(YEAR, 0)), rec_ev_months=", ".join(f"{pd.Timestamp(2000, m, 1):%b} {n}" for m, n in evm.items()),
             rec_omin_slope=round(fm.slope * 10, 2), rec_omin_p=round(fm.pvalue, 2), rec_omin_low=round(float(mins["min"].min()), 2),
             rec_omin_low_year=int(mins["min"].idxmin()), rec_omin_2026=round(float(mins.loc[YEAR, "min"]), 2) if YEAR in mins.index else None,
             rec_start=X["sig"].dropna().index.min().strftime("%Y"))
    return M


def bakun():
    p = os.path.join(lib.DATA, "bakun", "erdUI486hr.csv")
    if not os.path.exists(p):
        return None
    b = pd.read_csv(p, skiprows=[1])
    b["time"] = pd.to_datetime(b["time"]).dt.tz_localize(None)
    col = [c for c in b.columns if "upwell" in c.lower()][0]
    return b.set_index("time")[col].astype(float).resample("D").mean()


def fig_bakun(out):
    u = bakun()
    if u is None:
        return {}
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(wspace=0.3))
    cl = lib.on_year(lib.doy_clim(u, (2008, 2025), smooth=15), YEAR)
    a.fill_between(cl.index, cl["lo"], cl["hi"], color=S.BAND, lw=0, label="2008–25 10–90 %")
    a.plot(cl.index, cl["mean"], color=S.CLIM, lw=1, label="2008–25 mean")
    s = u[str(YEAR)].rolling(5, center=True, min_periods=3).mean()
    a.plot(s.index, s, color=S.RED, lw=1.2, label="2026 (5-day mean)")
    a.axhline(0, color=S.GREY, lw=0.6); a.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    a.set_ylabel("Upwelling index (m³/s per 100 m)"); a.legend(loc="lower center", ncol=1)
    a.set_title("Daily Bakun index, 48°N 125°W"); S.letter(a, "a")
    st, M = {}, {}
    for y in range(2008, u.index.year.max() + 1):
        x = u[str(y)].fillna(0).cumsum()
        if len(x) < 300 and y != u.index.year.max():
            continue
        st[y] = x[: f"{y}-07-31"].idxmin()
        b.plot(x.index.dayofyear, x.values / 1000, color=S.RED if y == YEAR else "#bdbdbd", lw=1.6 if y == YEAR else 0.7, zorder=3 if y == YEAR else 1)
    b.axhline(0, color=S.GREY, lw=0.6); b.set_xlabel("Day of year"); b.set_ylabel("Cumulative index (10³)")
    b.set_title("Cumulative upwelling index from 1 Jan; 2026 red"); S.letter(b, "b")
    S.save(fig, os.path.join(out, "fig_bakun.png"))
    sd = pd.Series({y: t.dayofyear for y, t in st.items()})
    base = sd.loc[2008:2025]
    M.update(bk_trans_2026=st[YEAR].strftime("%d %b") if YEAR in st else None,
             bk_trans_med=pd.Timestamp(2001, 1, 1) + pd.Timedelta(days=int(base.median()) - 1),
             bk_end=u.dropna().index.max().strftime("%d %b %Y"),
             bk_cui_2026=round(float(u[str(YEAR)].sum() / 1000), 1))
    last = u[str(YEAR)].dropna().index.max().dayofyear
    todate = pd.Series({y: u[str(y)][u[str(y)].index.dayofyear <= last].sum() / 1000 for y in range(2008, 2026)})
    M.update(bk_cui_base=f"{todate.min():.1f} to {todate.max():.1f}", bk_cui_rank=int((todate < M["bk_cui_2026"]).sum()) + 1,
             bk_nov_2026=round(float(u[f"{YEAR}-11"].mean()), 0),
             bk_nov_base=f"{min(u[f'{y}-11'].mean() for y in range(2008, 2026)):.0f} to {max(u[f'{y}-11'].mean() for y in range(2008, 2026)):.0f}")
    M["bk_trans_med"] = M["bk_trans_med"].strftime("%d %b")
    return M


def fig_renewal_watch(out):
    """Renewal criterion: is the water near the bottom of Juan de Fuca (JF2C) denser than
    the deep Strait of Georgia (SCVIP)?  Needs JF2C CTD from ONC."""
    J = lib.scalar("JF2C", "CTD")
    if J is None or "sigma_theta[kg/m3]" not in J:
        return {"rw_status": "waiting for JF2C CTD data",
                "rw_html": '<p class="warn">Waiting for the JF2C CTD record (ingested by ONC in December 2026); the harvester will pick it up and this figure will appear automatically.</p>'}
    js = J["sigma_theta[kg/m3]"].resample("D").mean()
    X, _ = deep("SCVIP")
    dd = (js - X["sig"]).dropna()
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.plot(dd.index, dd, color=S.GREY, lw=0.6); ax.plot(dd.rolling(15, center=True, min_periods=8).mean(), color="k", lw=1.2)
    ax.axhline(0, color=S.RED, lw=0.8, ls="--")
    ax.set_ylabel("σθ(JF2C) − σθ(SCVIP 300 m)\n(kg/m³)"); ax.set_title("Renewal watch: positive = Juan de Fuca bottom water denser than the deep Strait of Georgia")
    S.save(fig, os.path.join(out, "fig_renewal_watch.png"))
    html = ('<figure><img src="fig/fig_renewal_watch.png" alt="Renewal watch"><figcaption><b>Figure 5.4.</b> Daily potential-density difference '
            'between the bottom of Juan de Fuca Strait (JF2C CTD) and the 300 m Strait of Georgia (SCVIP); black: 15-day mean. Positive values mean the inflowing '
            'water is dense enough to sink to 300 m.</figcaption></figure>')
    return {"rw_html": html, "rw_status": "ok", "rw_last": round(float(dd.iloc[-1]), 3), "rw_lastdate": dd.index.max().strftime("%d %b %Y"),
            "rw_frac_pos": round(float((dd > 0).mean() * 100)), "rw_start": dd.index.min().strftime("%b %Y")}


def build(out):
    M = {}
    for f in (fig_deep_2026, fig_deep_record, fig_bakun, fig_renewal_watch):
        try:
            M.update(f(out))
        except Exception as e:
            print(f"deep {f.__name__}: {type(e).__name__}: {e}")
    return M
