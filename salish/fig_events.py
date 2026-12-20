"""Storm events and recovery times in the ONC HF-radar areas.

Idea borrowed from Morsheduzzaman et al. (2026, preprint; SSRN doi:10.2139/ssrn.7357267), who used HF radar on the
Louisiana-Mississippi-Alabama shelf to show that cold fronts push the surface flow into distinct regimes that recover
on different time scales (cross-shelf in 2-3 days, along-shelf anomaly for more than 10 days).

1. Strait of Georgia: storms from Sand Heads wind; the daily SOM state (fig_drivers.fig_som) before and after each
   storm; how many days until the surface returns to an ordinary state.
2. Juan de Fuca: reversals of the surface outflow; how long they last and how quickly the along- and cross-strait
   components recover.
"""
import os
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import lib, style as S

LAGS = np.arange(-3, 13)


def storms(stress, q=0.9, gap=4):
    """Days of the year-round top 10 % daily wind-stress magnitude, keeping the strongest day of each cluster."""
    thr = stress.quantile(q)
    d = stress[stress > thr].sort_values(ascending=False)
    keep = []
    for t in d.index:
        if all(abs((t - k).days) >= gap for k in keep):
            keep.append(t)
    return sorted(keep), float(thr)


def composite(series, events, lags=LAGS):
    M = np.full((len(events), len(lags)), np.nan)
    for i, t in enumerate(events):
        for j, l in enumerate(lags):
            v = series.get(t + pd.Timedelta(days=int(l)), np.nan)
            M[i, j] = v
    return M


def recovery_day(mean, base, lags=LAGS, frac=1 / np.e):
    """First lag >= 0 at which the composite anomaly has fallen to `frac` of its peak (e-folding)."""
    a = mean - base
    pos = lags >= 0
    pk = np.nanmax(np.abs(a[pos]))
    for l, v in zip(lags[pos], a[pos]):
        if l > lags[pos][np.nanargmax(np.abs(a[pos]))] and abs(v) <= frac * pk:
            return int(l)
    return None


# ---------------------------------------------------------------- 1. SoG: storms and SOM states
def fig_sog_recovery(out):
    import fig_drivers as D
    year0 = 2024
    U, V, lon, lat = D.radar_daily("SOGCS", [2024, 2025, 2026], year0)
    Uy, Vy = U.loc[str(year0)], V.loc[str(year0)]
    X = np.hstack([Uy.values, Vy.values]); good = np.isfinite(X).mean(1) >= 0.85
    Xg = np.where(np.isfinite(X[good]), X[good], np.nanmean(X[good], axis=0))
    W = D.train_som(Xg)
    n = U.shape[1]
    spd = np.hypot(W[:, :n], W[:, n:]).mean(1); order = np.argsort(spd); W = W[order]
    cls = D.som_classify(W, U, V) + 1                          # 1 weakest ... 6 strongest
    w = lib.sandheads_wind()
    tau = lib.wind_stress(w["WSPD"], w["WDIR"], 0.0) ** 2 + lib.wind_stress(w["WSPD"], w["WDIR"], 90.0) ** 2
    mag = np.sqrt(tau).resample("D").mean()["2024":"2026"]
    ev, thr = storms(mag)
    ev = [t for t in ev if cls.get(t, np.nan) == cls.get(t, np.nan)]          # radar day exists
    C = composite(cls, ev)
    Cw = composite(mag, ev)
    base = float(cls.median())
    # recovery: first day >= 1 after the storm with state <= the median state
    rec = []
    for t in ev:
        r = None
        for l in range(1, 13):
            v = cls.get(t + pd.Timedelta(days=l), np.nan)
            if v == v and v <= base:
                r = l; break
        rec.append(r)
    rec = pd.Series(rec, index=ev, dtype=float)
    pushed = [cls.get(t, np.nan) >= 5 or cls.get(t + pd.Timedelta(days=1), np.nan) >= 5 for t in ev]
    rec_p = rec[pushed]
    # transitions on the storm day
    pre = np.nanmean(composite(cls, ev, np.array([-2, -1])), 1)
    on = composite(cls, ev, np.array([0, 1])).max(1)
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=0.75, width_ratios=[1.3, 1, 1]))
    m, sd = np.nanmean(C, 0), np.nanstd(C, 0)
    a.fill_between(LAGS, m - sd, m + sd, color=S.BAND, lw=0)
    a.plot(LAGS, m, "o-", color=S.BLUE, ms=3, label="SOM state (mean ± SD)")
    a.axhline(base, color=S.GREY, ls="--", lw=0.8, label=f"median state ({base:.0f})")
    a.axvline(0, color=S.RED, lw=0.8)
    a.set_xlabel("Days from storm peak"); a.set_ylabel("SOM state (1 weak … 6 strong)"); a.set_ylim(1, 6)
    a.set_title(f"{len(ev)} storms, Sand Heads, 2024–26", fontsize=8.5); a.legend(fontsize=6.5, loc="upper right")
    a2 = a.twinx(); a2.plot(LAGS, np.nanmean(Cw, 0), color=S.ORANGE, lw=1); a2.set_ylabel("Wind stress (N/m²)", color=S.ORANGE, fontsize=7)
    a2.tick_params(labelsize=6.5, colors=S.ORANGE); a2.spines["right"].set_visible(True)
    vals = rec_p.dropna().astype(int)
    b.hist(vals, bins=np.arange(0.5, 13.5), color=S.BLUE, rwidth=0.85)
    b.set_xlabel("Days to return to an ordinary state"); b.set_ylabel("Storms"); b.set_title(f"Recovery of the {len(rec_p)} storms\nthat reached state 5–6", fontsize=8.5)
    ok = np.isfinite(pre) & np.isfinite(on)
    T = pd.crosstab(pd.Series(np.round(pre[ok]), name="before"), pd.Series(on[ok], name="storm"))
    T = T.reindex(index=range(1, 7), columns=range(1, 7), fill_value=0)
    c.imshow(T.values, cmap="Blues", origin="lower", extent=(0.5, 6.5, 0.5, 6.5))
    for i in range(6):
        for j in range(6):
            if T.values[i, j]:
                c.text(j + 1, i + 1, int(T.values[i, j]), ha="center", va="center", fontsize=6.5)
    c.set_xlabel("State on storm day"); c.set_ylabel("State before storm"); c.set_title("Where storms push the surface", fontsize=8.5)
    S.save(fig, os.path.join(out, "fig_sog_recovery.png"))
    jump = float(np.nanmean(on - pre))
    return dict(rc_n=len(ev), rc_thr=round(thr, 3), rc_med=int(np.median(vals)) if len(vals) else None,
                rc_q75=int(np.percentile(vals, 75)) if len(vals) else None, rc_none=int(rec.isna().sum()),
                rc_jump=round(jump, 1), rc_to6=int((on == 6).sum()), rc_base=int(base), rc_npushed=int(len(rec_p)),
                rc_frac2=round(float((vals <= 2).mean()) * 100) if len(vals) else None)


# ---------------------------------------------------------------- 2. JdF: reversal persistence
def fig_jdf_reversals(out):
    h = lib.jdf_outflow_hourly("box")
    ax_ = lib.JDF_AXIS
    al = lib.subtidal_daily(h["along"])
    cr = lib.subtidal_daily(lib.along(h["u"], h["v"], ax_ + 90))
    clim_al = lib.on_year(lib.doy_clim(al, lib.BASE_JDF), 2001)
    def anom(s, cl):
        d = np.minimum(s.index.dayofyear, 365)
        return s - cl["mean"].reindex(pd.date_range("2001-01-01", periods=365)).values[d - 1]
    clim_cr = lib.on_year(lib.doy_clim(cr, lib.BASE_JDF), 2001)
    aa, ca = anom(al, clim_al), anom(cr, clim_cr)
    neg = (al < 0).astype(float).where(al.notna())
    # reversal onsets: first negative day after >= 3 positive days
    on = [t for t in al.index[3:] if neg.get(t) == 1 and all(neg.get(t - pd.Timedelta(days=k)) == 0 for k in (1, 2, 3))]
    dur, back = [], []
    for t in on:
        d = 0
        while neg.get(t + pd.Timedelta(days=d)) == 1:
            d += 1
        dur.append(d)
        # days from onset until along anomaly is back within 25 % of its extreme and stays positive-side
        seg = aa[t: t + pd.Timedelta(days=20)]
        mn = seg.iloc[:max(d, 1) + 1].min()
        r = next((i for i, v in enumerate(seg.values) if i >= d and v >= 0.25 * mn), None)
        back.append(r)
    R = pd.DataFrame({"onset": on, "duration": dur, "recovery": back})
    lags = np.arange(-3, 16)
    Ca, Cc = composite(aa, on, lags), composite(ca, on, lags)
    ma, mc = np.nanmean(Ca, 0), np.nanmean(Cc, 0)
    def efold(mean):
        pos = lags >= 0; a = mean[pos]; l = lags[pos]
        k = int(np.nanargmax(np.abs(a))); pk = abs(a[k])
        for i in range(k + 1, len(a)):
            if abs(a[i]) <= pk / np.e:
                return int(l[i] - l[k])
        return None
    ea, ec = efold(ma), efold(mc)
    nov = R[(R["onset"] >= "2026-11-01") & (R["onset"] < "2026-12-01")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=0.35, width_ratios=[1.3, 1]))
    for M_, m_, col, lab in [(Ca, ma, S.BLUE, "along-strait (288°T)"), (Cc, mc, S.ORANGE, "cross-strait")]:
        a.fill_between(lags, m_ - np.nanstd(M_, 0) / np.sqrt(np.sum(np.isfinite(M_), 0)), m_ + np.nanstd(M_, 0) / np.sqrt(np.sum(np.isfinite(M_), 0)),
                       color=col, alpha=0.2, lw=0)
        a.plot(lags, m_, "o-", color=col, ms=3, label=lab)
    a.axhline(0, color=S.GREY, lw=0.6); a.axvline(0, color=S.RED, lw=0.8)
    a.set_xlabel("Days from reversal onset"); a.set_ylabel("Anomaly from 2020–25 (cm/s)")
    a.set_title(f"Composite of {len(on)} reversals, 2020–26 (± s.e.)", fontsize=8.5); a.legend(fontsize=6.5)
    b.scatter(R["duration"], R["recovery"], s=12, color=S.GREY, label="2020–26")
    if len(nov):
        b.scatter(nov["duration"], nov["recovery"], s=30, color=S.RED, label="Nov 2026")
    b.set_xlabel("Reversal length (days)"); b.set_ylabel("Days to recover (along-strait)")
    b.set_title("Each reversal", fontsize=8.5); b.legend(fontsize=6.5)
    S.save(fig, os.path.join(out, "fig_jdf_reversals.png"))
    ok = R.dropna()
    return dict(rv_n=len(on), rv_dur_med=int(np.median(dur)) if dur else None, rv_dur_max=int(max(dur)) if dur else None,
                rv_rec_med=int(ok["recovery"].median()) if len(ok) else None, rv_efold_al=ea, rv_efold_cr=ec,
                rv_nov=", ".join(f"{r.onset:%d %b}: {r.duration} d long, back in {int(r.recovery) if r.recovery == r.recovery else '>20'} d" for r in nov.itertuples()) or "none",
                rv_frac_long=round(float(np.mean(np.array(dur) >= 3)) * 100) if dur else None)


# ---------------------------------------------------------------- 3. Ideas from the cold-front preprint, tested on ONC radar
def _section_weights(pos, lo=None, hi=None):
    """Voronoi widths (km) of points `pos` (km) along a line; ends extended by half a spacing or to lo/hi."""
    o = np.argsort(pos); p = pos[o]
    mid = (p[1:] + p[:-1]) / 2
    a = p[0] - (mid[0] - p[0]) if lo is None else lo
    b = p[-1] + (p[-1] - mid[-1]) if hi is None else hi
    return o, np.diff(np.r_[a, mid, b])


def fig_sog_sequence_flush(out):
    """(a) Do storms that follow another storm within 3-8 days push the surface further or recover differently?
    (b) Surface flushing time of a box off the Fraser mouth from the outward residual flow across its four sides."""
    from scipy import stats
    import fig_drivers as D
    year0 = 2024
    U, V, lon, lat = D.radar_daily("SOGCS", [2024, 2025, 2026], year0)
    Uy, Vy = U.loc[str(year0)], V.loc[str(year0)]
    X = np.hstack([Uy.values, Vy.values]); good = np.isfinite(X).mean(1) >= 0.85
    Xg = np.where(np.isfinite(X[good]), X[good], np.nanmean(X[good], axis=0))
    W = D.train_som(Xg); n = U.shape[1]
    W = W[np.argsort(np.hypot(W[:, :n], W[:, n:]).mean(1))]
    cls = D.som_classify(W, U, V) + 1
    w = lib.sandheads_wind()
    tau = lib.wind_stress(w["WSPD"], w["WDIR"], 0.0) ** 2 + lib.wind_stress(w["WSPD"], w["WDIR"], 90.0) ** 2
    mag = np.sqrt(tau).resample("D").mean()["2024":"2026"]
    ev, thr = storms(mag)
    ev = [t for t in ev if cls.get(t, np.nan) == cls.get(t, np.nan)]
    base = float(cls.median()); strong = mag > thr
    rows = []
    for t in ev:
        r = np.nan
        for l in range(1, 13):
            v = cls.get(t + pd.Timedelta(days=l), np.nan)
            if v == v and v <= base:
                r = l; break
        rows.append(dict(t=t, prior=bool(strong[t - pd.Timedelta(days=8):t - pd.Timedelta(days=3)].any()), stress=float(mag[t]),
                         on=np.nanmax([cls.get(t + pd.Timedelta(days=k), np.nan) for k in (0, 1)]), rec=r))
    Sx = pd.DataFrame(rows).set_index("t")
    A, B = Sx[Sx.prior], Sx[~Sx.prior]
    p_on = stats.mannwhitneyu(A["on"].dropna(), B["on"].dropna()).pvalue
    p_rec = stats.mannwhitneyu(A["rec"].dropna(), B["rec"].dropna()).pvalue
    p_st = stats.mannwhitneyu(A["stress"], B["stress"]).pvalue
    # plume box flushing time
    BOX = dict(lon=(-123.55, -123.30), lat=(49.0, 49.2))
    c_lat = np.mean(BOX["lat"]); kx = 111.32 * np.cos(np.deg2rad(c_lat)); ky = 110.57
    x = (lon - BOX["lon"][0]) * kx; y = (lat - BOX["lat"][0]) * ky
    X1 = (BOX["lon"][1] - BOX["lon"][0]) * kx; Y1 = (BOX["lat"][1] - BOX["lat"][0]) * ky
    inside = (x >= 0) & (x <= X1) & (y >= 0) & (y <= Y1); band = 0.75
    Qout = np.zeros(len(U)); covs = []
    for m, nv, pos, Ls in [(x < band, (-1, 0), y, Y1), (x > X1 - band, (1, 0), y, Y1), (y < band, (0, -1), x, X1), (y > Y1 - band, (0, 1), x, X1)]:
        m = m & inside
        o, wd = _section_weights(pos[m], 0.0, Ls)
        vn = ((U.values[:, m] * nv[0] + V.values[:, m] * nv[1])[:, o]) / 100.0
        covs.append(np.isfinite(vn).mean(1))
        vf = np.where(np.isfinite(vn), vn, np.nanmean(vn, axis=1, keepdims=True))
        Qout += (np.clip(vf, 0, None) * wd * 1000).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        tf = pd.Series(X1 * Y1 * 1e6 / Qout / 86400, index=U.index)
    tf[np.min(np.vstack(covs), axis=0) < 0.7] = np.nan
    sday = pd.Series(False, index=tf.index)
    for t in ev:
        sday[t:t + pd.Timedelta(days=1)] = True
    Qf = lib.fraser()["Q"].astype(float).reindex(tf.index)
    ok = tf.notna() & Qf.notna()
    terc = pd.qcut(Qf[ok], 3, labels=["low", "middle", "high"])
    p_fl = stats.mannwhitneyu(tf[sday].dropna(), tf[~sday].dropna()).pvalue

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(wspace=0.45))
    rng = np.random.default_rng(1)
    for i, (G, lab, col) in enumerate([(B, "isolated", S.BLUE), (A, "within 3–8 d\nof another storm", S.ORANGE)]):
        a.scatter(i + rng.uniform(-0.12, 0.12, len(G)), G["on"] + rng.uniform(-0.12, 0.12, len(G)), s=10, color=col, alpha=0.7)
        a.plot([i - 0.25, i + 0.25], [G["on"].median()] * 2, color="k", lw=1.5)
    a.set_xticks([0, 1]); a.set_xticklabels([f"isolated\n(n = {len(B)})", f"after another storm\n(n = {len(A)})"], fontsize=7)
    a.set_ylabel("SOM state on storm day (1 weak … 6 strong)"); a.set_ylim(0.5, 6.5)
    a.set_title(f"Preceded storms: p = {p_on:.2f} (state), {p_rec:.2f} (recovery)", fontsize=8.5); S.letter(a, "a")
    data = [tf[ok][terc == k].dropna().values for k in ["low", "middle", "high"]] + [tf[sday].dropna().values]
    bp = b.boxplot(data, widths=0.55, showfliers=False, patch_artist=True)
    for patch, col in zip(bp["boxes"], [S.BAND, S.BAND, S.BAND, "#f6d7b8"]):
        patch.set_facecolor(col)
    for med in bp["medians"]:
        med.set_color("k")
    b.set_xticks([1, 2, 3, 4]); b.set_xticklabels(["low", "middle", "high", "storm\ndays"], fontsize=7)
    b.set_xlabel("Fraser discharge (terciles)", fontsize=7.5); b.set_ylabel("Surface flushing time (days)")
    b.set_title(f"Box off the Fraser mouth, {X1:.0f} × {Y1:.0f} km, {int(tf.notna().sum())} days", fontsize=8.5); S.letter(b, "b")
    S.save(fig, os.path.join(out, "fig_sog_sequence_flush.png"))
    return dict(sq_n_prior=len(A), sq_n_iso=len(B), sq_on_prior=f"{A['on'].mean():.1f}", sq_on_iso=f"{B['on'].mean():.1f}", sq_p_on=f"{p_on:.2f}",
                sq_rec_prior=f"{A['rec'].median():.0f}", sq_rec_iso=f"{B['rec'].median():.0f}", sq_p_rec=f"{p_rec:.2f}",
                sq_st_prior=f"{A['stress'].median():.3f}", sq_st_iso=f"{B['stress'].median():.3f}", sq_p_st=f"{p_st:.2f}",
                fl_box=f"{X1:.0f} × {Y1:.0f} km", fl_n=int(tf.notna().sum()), fl_med=f"{tf.median():.1f}", fl_q25=f"{tf.quantile(.25):.1f}", fl_q75=f"{tf.quantile(.75):.1f}",
                fl_low=f"{tf[ok][terc == 'low'].median():.2f}", fl_high=f"{tf[ok][terc == 'high'].median():.2f}",
                fl_storm=f"{tf[sday].median():.2f}", fl_other=f"{tf[~sday].median():.2f}", fl_p=f"{p_fl:.2f}")


def jdf_section_daily():
    """Daily seaward surface transport per metre of depth (m2/s) across the central JFCS section, its length L (km) and cell count."""
    import fig_drivers as D
    U, V, lon, lat = D.radar_daily("JFCS", list(range(2020, pd.Timestamp.now().year + 1)), 2024, cov=0.6)
    c_lat, c_lon = np.mean(lib.JDF_BOX["lat"]), np.mean(lib.JDF_BOX["lon"])
    kx = 111.32 * np.cos(np.deg2rad(c_lat)); ky = 110.57
    x = (lon - c_lon) * kx; y = (lat - c_lat) * ky
    ang = np.deg2rad(lib.JDF_AXIS); ea = np.array([np.sin(ang), np.cos(ang)])
    al = x * ea[0] + y * ea[1]; cr = -x * ea[1] + y * ea[0]
    sel = np.abs(al) < 1.2
    o, wd = _section_weights(cr[sel])
    vn = ((U.values[:, sel] * ea[0] + V.values[:, sel] * ea[1])[:, o]) / 100.0
    good = np.isfinite(vn).mean(1) >= 0.7
    vf = np.where(np.isfinite(vn), vn, np.nanmean(vn, axis=1, keepdims=True))
    Q = pd.Series(np.where(good, (vf * wd * 1000).sum(1), np.nan), index=U.index)          # m2/s (per metre of depth)
    return Q, float(wd.sum()), int(sel.sum())


def fig_jdf_section(out):
    """Surface transport per metre of depth across a cross-strait section of Juan de Fuca Strait (JFCS), Voronoi-weighted."""
    Q, L, ncell = jdf_section_daily()
    box = lib.subtidal_daily(lib.jdf_outflow_hourly("box")["along"])
    r = pd.concat([Q, box], axis=1).dropna().corr().iloc[0, 1]
    mon = Q.groupby(Q.index.month).mean()
    nov = Q[Q.index.month == 11]; novy = nov.groupby(nov.index.year).agg(["mean", "count"]); novy = novy[novy["count"] >= 20]["mean"]
    yr = pd.Timestamp.now().year
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw=dict(wspace=0.4, width_ratios=[1.6, 1]))
    q7 = Q.rolling(7, center=True, min_periods=4).mean()
    for y_ in sorted(set(Q.index.year)):
        z = q7[str(y_)]
        a.plot(z.index.dayofyear, z.values / L, color=S.RED if y_ == yr else S.BAND, lw=1.3 if y_ == yr else 0.7, label=str(y_) if y_ == yr else None)
    a.plot(mon.index * 30.4 - 15, mon.values / L, "o-", color=S.CLIM, ms=3, lw=1, label="monthly mean, all years")
    a.axhline(0, color=S.GREY, lw=0.6); a.set_xlabel("Day of year"); a.set_ylabel("Seaward transport (m²/s per km)")
    a.set_title(f"Across a {L:.0f} km section, 7-day means", fontsize=8.5); a.legend(fontsize=6.5); S.letter(a, "a")
    b.bar(novy.index, novy.values / L, color=[S.RED if y_ == yr else S.BLUE for y_ in novy.index], width=0.7)
    b.set_ylabel("November mean (m²/s per km)"); b.set_title("November, by year", fontsize=8.5); b.tick_params(axis="x", labelsize=7); S.letter(b, "b")
    S.save(fig, os.path.join(out, "fig_jdf_section.png"))
    rk = int((novy <= novy.get(yr, np.nan)).sum()) if yr in novy.index else None
    return dict(sec_L=f"{L:.0f}", sec_ncell=ncell, sec_mean=f"{Q.mean() / L:.0f}", sec_r=f"{r:.2f}",
                sec_max_month=pd.Timestamp(2001, int(mon.idxmax()), 1).strftime("%B"), sec_max=f"{mon.max() / L:.0f}",
                sec_min_month=pd.Timestamp(2001, int(mon.idxmin()), 1).strftime("%B"), sec_min=f"{mon.min() / L:.0f}",
                sec_nov=f"{novy.get(yr, np.nan) / L:.0f}", sec_nov_rank=({1: "lowest", 2: "second lowest", 3: "third lowest"}.get(rk, f"{rk}th lowest") if rk else "—"), sec_vel=f"{Q.mean() / L / 10:.1f}", sec_nov_n=len(novy), sec_days=int(Q.notna().sum()))


def build(out):
    M = {}
    for f in (fig_sog_recovery, fig_jdf_reversals, fig_sog_sequence_flush, fig_jdf_section):
        try:
            M.update(f(out))
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"events {f.__name__}: {type(e).__name__}: {e}")
    return M
