"""Renewal page, Section 4c - how much of the deep-oxygen trend warming alone would cause.

After Mascarenas et al. (2026, Research Square preprint, doi:10.21203/rs.3.rs-8565389/v1), who split the
century-long bottom-oxygen trends in Puget Sound into a solubility part (oxygen saturation from temperature and
salinity, Garcia & Gordon 1992) and the rest. Here the same split is made on ONC's 300 m (SCVIP) and 170 m
(SEVIP) records: for every year with at least MIN_DAYS days of CTD and oxygen data, the annual mean of observed
oxygen, of its saturation value O2sat (TEOS-10 gsw.O2sol) and of their difference, plus the same means over the
lowest-oxygen 15 % of days of the year (a stand-in for the annual minimum, as in Mascarenas et al.). Trends are
Theil-Sen slopes with 95 % intervals and Mann-Kendall (Kendall tau) p values. Daily data and QC from fig_deep.deep().
"""
import os
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import gsw
import lib, style as S
import fig_deep

SITES = {"SCVIP": (-123.4257, 49.0398, 300.0, "SCVIP, 300 m"), "SEVIP": (-123.3170, 49.0426, 170.0, "SEVIP, 170 m")}
MIN_DAYS = 250
LOW_Q = 0.15


def annual(code):
    lon, lat, p, _ = SITES[code]
    d, _ = fig_deep.deep(code)
    d = d.dropna(subset=["T", "S", "O2"])
    SA = gsw.SA_from_SP(d["S"].values, p, lon, lat)
    CT = gsw.CT_from_t(SA, d["T"].values, p)
    sig0 = gsw.sigma0(SA, CT)
    x = pd.DataFrame({"T": d["T"].values,
                      "o2": d["O2"].values * 44.6596 / ((1000.0 + sig0) / 1000.0),   # mL/L -> umol/kg
                      "sat": gsw.O2sol(SA, CT, p, lon, lat)}, index=d.index)
    x["aou"] = x["sat"] - x["o2"]
    rows = []
    for y, g in x.groupby(x.index.year):
        if len(g) < MIN_DAYS:
            continue
        lo = g[g["o2"] <= g["o2"].quantile(LOW_Q)]
        rows.append(dict(year=y, n=len(g), T=g["T"].mean(), o2=g["o2"].mean(), sat=g["sat"].mean(), aou=g["aou"].mean(),
                         o2lo=lo["o2"].mean(), satlo=lo["sat"].mean()))
    return pd.DataFrame(rows).set_index("year")


def trend(s):
    s = s.dropna()
    sl, ic, lo, hi = stats.theilslopes(s.values, s.index.values)
    p = stats.kendalltau(s.index.values, s.values).pvalue
    return dict(slope=sl * 10, lo=lo * 10, hi=hi * 10, p=p, icpt=ic)      # per decade


def build(figdir):
    out = {}
    fig, ax = plt.subplots(2, 2, figsize=(11, 6.2), sharex=True)
    for j, code in enumerate(SITES):
        a = annual(code); k = code.lower()
        a.round(3).to_csv(os.path.join(lib.CACHE, f"oxygen_solubility_{code}.csv"))
        tr = {c: trend(a[c]) for c in ["T", "o2", "sat", "aou", "o2lo", "satlo"]}
        dsat_dT = np.polyfit(a["T"], a["sat"], 1)[0]
        out.update({f"os_{k}_n": len(a), f"os_{k}_years": f"{a.index.min()}–{a.index.max()}",
                    f"os_{k}_dsat_dT": round(float(dsat_dT), 1)})
        for c, t in tr.items():
            dec = 3 if c == "T" else 1
            out.update({f"os_{k}_{c}_slope": round(t["slope"], dec), f"os_{k}_{c}_lo": round(t["lo"], dec),
                        f"os_{k}_{c}_hi": round(t["hi"], dec), f"os_{k}_{c}_p": round(t["p"], 2)})
        yrs = a.index.values
        top, bot = ax[0, j], ax[1, j]
        for c, col, lab in [("o2", S.BLUE, "observed O2"), ("sat", S.ORANGE, "O2 at saturation (solubility)")]:
            m0 = a[c].mean()
            top.plot(yrs, a[c] - m0, "o-", color=col, ms=4, lw=1, label=f"{lab} (mean {m0:.0f})")
            top.plot(yrs, tr[c]["icpt"] + tr[c]["slope"] / 10 * yrs - m0, "--", color=col, lw=0.9)
        top.set_ylabel("annual mean minus record mean\n(µmol/kg)"); top.legend(fontsize=7, loc="best", framealpha=0.6)
        top.set_title(f"{SITES[code][3]}: O2sat {tr['sat']['slope']:+.1f} [{tr['sat']['lo']:+.1f}, {tr['sat']['hi']:+.1f}], "
                      f"observed {tr['o2']['slope']:+.1f} [{tr['o2']['lo']:+.1f}, {tr['o2']['hi']:+.1f}] µmol/kg per decade",
                      fontsize=8, loc="left")
        for c, col, lab in [("o2lo", S.BLUE, "observed O2, lowest 15 % of days"), ("satlo", S.ORANGE, "O2sat on those days")]:
            m0 = a[c].mean()
            bot.plot(yrs, a[c] - m0, "s-", color=col, ms=3.5, lw=1, label=f"{lab} (mean {m0:.0f})")
            bot.plot(yrs, tr[c]["icpt"] + tr[c]["slope"] / 10 * yrs - m0, "--", color=col, lw=0.9)
        bot.set_ylabel("minus record mean (µmol/kg)")
        bot.xaxis.set_major_locator(plt.MaxNLocator(integer=True)); bot.legend(fontsize=7, loc="best", framealpha=0.6)
        bot.set_title(f"low-oxygen days: O2sat {tr['satlo']['slope']:+.1f}, observed {tr['o2lo']['slope']:+.1f} µmol/kg per decade",
                      fontsize=8, loc="left")
    fig.suptitle("Deep oxygen and the part set by solubility (Theil-Sen trends, dashed; 95 % intervals in brackets)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "fig_oxygen_solubility.png"), dpi=150)
    plt.close(fig)
    lib.save_metrics("renewal", out)
    return out
