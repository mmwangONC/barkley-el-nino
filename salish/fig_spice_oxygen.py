"""Renewal page, Section 4b - oxygen against spiciness in spring, after Maier, Ianson & Hamme (2026,
EGUsphere preprint egusphere-2026-4197).

Maier et al. relate spring oxygen on isopycnals over the Vancouver Island slope to spiciness (TEOS-10,
McDougall & Krzysik 2015, reference pressure 0): warmer, saltier (spicier) water of southern origin carries
less oxygen, about 11-13 umol/kg less per 0.1 kg/m3 of spiciness. Here the same relation is tested at fixed
depth on ONC's moored CTD and oxygen records, one point per year: the April-June mean of spiciness0 and of
oxygen (umol/kg), at AS04 (eastern Juan de Fuca, ~113 dbar; the source water of the sills), SEVIP (170 m)
and SCVIP (300 m) in the Strait of Georgia. At a fixed depth spiciness also changes when isopycnals move,
so a second fit adds sigma0 as a covariate: if the slope holds with density fixed, the relation is one of
water mass, not of heave.

AS04 oxygen of 2026 comes from a new deployment whose calibration had not been checked when it was harvested
(see the Source-water watch text); 2026 is shown but not used in the fit.
"""
import os
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import gsw
import lib, style as S

SITES = {  # code: (lon, lat, label)
    "AS04": (-123.3911, 48.3007, "AS04, eastern Juan de Fuca (~113 dbar)"),
    "SEVIP": (-123.3170, 49.0426, "SEVIP, Strait of Georgia East (170 m)"),
    "SCVIP": (-123.4257, 49.0398, "SCVIP, Strait of Georgia Central (300 m)"),
}
MONTHS = (4, 5, 6)                 # April-June: the spring (early upwelling) season used by Maier et al.
MIN_DAYS = 45                      # days with both CTD and oxygen needed for a spring mean
UNVERIFIED = {("AS04", 2026)}      # shown, not fitted
PAPER = (-13.0, -11.0)             # umol/kg per 0.1 kg/m3 spiciness, slope isopycnals 26.0-26.6, spring


def daily_site(code):
    C = lib.scalar(code, "CTD"); O = lib.scalar(code, "OXYSENSOR")
    if C is None or O is None:
        return None
    lon, lat, _ = SITES[code]
    d = pd.DataFrame({"SP": lib.daily(C["salinity[psu]"]), "t": lib.daily(C["temperature[C]"]),
                      "p": lib.daily(C["pressure[decibar]"]), "o2ml": lib.daily(O["oxygen_corrected[ml/l]"])}).dropna()
    d = d[(d.SP > 20) & (d.SP < 35) & (d.o2ml > 0) & (d.o2ml < 10)]
    SA = gsw.SA_from_SP(d.SP.values, d.p.values, lon, lat)
    CT = gsw.CT_from_t(SA, d.t.values, d.p.values)
    d["spice"] = gsw.spiciness0(SA, CT)
    d["sig0"] = gsw.sigma0(SA, CT)
    d["o2"] = d.o2ml * 44.6596 / ((1000.0 + d.sig0) / 1000.0)        # mL/L -> umol/kg
    return d


def spring_means(d):
    s = d[d.index.month.isin(MONTHS)]
    g = s.groupby(s.index.year)
    m = g[["spice", "sig0", "o2"]].mean(); m["n"] = g.size()
    return m[m.n >= MIN_DAYS]


def fit(m):
    """O2 on spiciness (per 0.1) and, second, on spiciness and sigma0. Returns dict."""
    x = m.spice.values; y = m.o2.values; n = len(m)
    if n < 5:
        return None
    A = np.column_stack([np.ones(n), x])
    b, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ b
    se = np.sqrt(res @ res / (n - 2) / ((x - x.mean()) ** 2).sum())
    r = np.corrcoef(x, y)[0, 1]
    A2 = np.column_stack([np.ones(n), x, m.sig0.values])
    b2, *_ = np.linalg.lstsq(A2, y, rcond=None)
    res2 = y - A2 @ b2
    cov = np.linalg.inv(A2.T @ A2) * (res2 @ res2) / max(n - 3, 1)
    from scipy import stats
    tq = stats.t.ppf(0.975, n - 2)
    return dict(n=n, r=r, slope=b[1] / 10, ci=tq * se / 10, icpt=b[0],
                slope_sig=b2[1] / 10, se_sig=np.sqrt(cov[1, 1]) / 10, r_spice_sig=np.corrcoef(x, m.sig0.values)[0, 1],
                p=2 * (1 - stats.t.cdf(abs(b[1] / se), n - 2)))


def build(figdir):
    out = {}
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.4))
    for a, code in zip(ax, SITES):
        d = daily_site(code)
        key = code.lower()
        if d is None or d.empty:
            a.set_visible(False); continue
        m = spring_means(d)
        use = m[[(code, y) not in UNVERIFIED for y in m.index]]
        f = fit(use)
        a.scatter(use.spice, use.o2, c=use.index, cmap="viridis", s=36, zorder=3, edgecolor="k", lw=0.4)
        for y, r in m.iterrows():
            a.annotate(str(y)[2:], (r.spice, r.o2), fontsize=7, xytext=(3, 2), textcoords="offset points")
        held = m[[(code, y) in UNVERIFIED for y in m.index]]
        if len(held):
            a.scatter(held.spice, held.o2, facecolor="none", edgecolor="r", s=44, zorder=3, label="not fitted (unverified)")
            a.legend(fontsize=7, loc="lower left")
        if f:
            xs = np.linspace(use.spice.min(), use.spice.max(), 10)
            a.plot(xs, f["icpt"] + f["slope"] * 10 * xs, "k-", lw=1.2)
            xm, ym = use.spice.mean(), use.o2.mean()
            for s_ in PAPER:
                a.plot(xs, ym + s_ * 10 * (xs - xm), color="0.6", ls="--", lw=0.9)
            a.set_title(f"{SITES[code][2]}\nslope {f['slope']:.1f} ± {f['ci']:.1f} µmol/kg per 0.1, r = {f['r']:.2f}, n = {f['n']}",
                        fontsize=9, loc="left")
            out.update({f"so_{key}_slope": round(f["slope"], 1), f"so_{key}_ci": round(f["ci"], 1), f"so_{key}_r": round(f["r"], 2),
                        f"so_{key}_n": int(f["n"]), f"so_{key}_p": round(f["p"], 3),
                        f"so_{key}_slope_sig": round(f["slope_sig"], 1), f"so_{key}_se_sig": round(f["se_sig"], 1),
                        f"so_{key}_r_spice_sig": round(f["r_spice_sig"], 2),
                        f"so_{key}_years": f"{use.index.min()}–{use.index.max()}"})
        for y in (2016, 2026):
            if y in m.index:
                out[f"so_{key}_spice_{y}"] = round(float(m.loc[y, "spice"]), 2)
                out[f"so_{key}_o2_{y}"] = int(round(float(m.loc[y, "o2"])))
        out[f"so_{key}_spice_med"] = round(float(use.spice.median()), 2)
        out[f"so_{key}_o2_med"] = int(round(float(use.o2.median())))
        a.set_xlabel("spiciness0, April–June mean (kg/m³)"); a.set_ylabel("oxygen, April–June mean (µmol/kg)")
        m.round(4).to_csv(os.path.join(lib.CACHE, f"spice_oxygen_{code}.csv"))
    fig.suptitle("Spring oxygen against spiciness at fixed depth (one point per year; dashed: slopes of −11 and −13 µmol/kg per 0.1 "
                 "from Maier et al. 2026, through the mean)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "fig_spice_oxygen.png"), dpi=150)
    plt.close(fig)
    lib.save_metrics("renewal", out)
    return out
