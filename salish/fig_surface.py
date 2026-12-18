"""Page 6 - the Fraser River and the Strait of Georgia surface layer."""
import os
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, matplotlib.dates as mdates
from scipy import stats
import lib, style as S

YEAR = 2026


def fig_fraser(out):
    F = lib.fraser()["Q"].astype(float)
    cl = lib.doy_clim(F, (1912, 2024), smooth=7)
    x = lib.on_year(cl, YEAR)
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.fill_between(x.index, x["lo"], x["hi"], color=S.BAND, lw=0, label="1912–2024 10–90 %")
    ax.plot(x.index, x["mean"], color=S.CLIM, lw=1, label="1912–2024 mean")
    q25 = F["2025"].copy(); q25.index = q25.index + pd.DateOffset(years=1)
    ax.plot(q25.index, q25, color=S.BLUE, lw=1, ls="--", label="2025")
    q26 = F[str(YEAR)]
    ax.plot(q26.index, q26, color=S.RED, lw=1.6, label="2026")
    ax.set_xlim(x.index[0], x.index[-1]); ax.set_ylim(0, None)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b")); ax.set_ylabel("Discharge (m³/s)")
    ax.legend(loc="upper left"); ax.set_title("Fraser River at Hope (08MF005): 2025 and 2026 against 1912–2024")
    S.save(fig, os.path.join(out, "fig_fraser_2026.png"))
    ann = F.groupby(F.index.year)
    pk = ann.max(); amjj = F[F.index.month.isin([4, 5, 6, 7])].groupby(lambda t: t.year).mean()
    base_pk = pk.loc[1912:2024]; base_m = amjj.loc[1912:2024]
    st = lib.fraser()["status"]
    M = {"fr_end": F.dropna().index.max().strftime("%d %b %Y")}
    for y in (2025, YEAR):
        M[f"fr_pk_{y}"] = int(round(pk[y])); M[f"fr_pk_{y}_date"] = F[str(y)].idxmax().strftime("%d %b")
        M[f"fr_pk_{y}_pct"] = int(round((base_pk < pk[y]).mean() * 100))
        M[f"fr_amjj_{y}"] = int(round(amjj[y])); M[f"fr_amjj_{y}_pct"] = int(round((base_m < amjj[y]).mean() * 100))
    M["fr_pk_median"] = int(round(base_pk.median())); M["fr_amjj_median"] = int(round(base_m.median()))
    M["fr_status_2026"] = ", ".join(sorted(set(st[str(YEAR)].dropna())))
    return M


def fig_sog_outflow(out):
    J = lib.subtidal_daily(lib.sog_outflow_hourly()["along"])
    cl = lib.doy_clim(J, (2020, 2025))
    c = lib.on_year(cl, YEAR)
    s = J[str(YEAR)]
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    ax.fill_between(c.index, c["lo"], c["hi"], color=S.BAND, lw=0, label="2020–25 10–90 %")
    ax.plot(c.index, c["mean"], color=S.CLIM, lw=1, ls="--", label="2020–25 mean")
    ax.plot(s.index, s, color=S.RED, lw=1.3, label="2026"); ax.axhline(0, color=S.GREY, lw=0.6)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b")); ax.set_xlim(c.index[0], c.index[-1])
    ax.set_ylabel("Subtidal surface current\n(cm/s, + seaward 305°T)"); ax.legend(loc="upper left", ncol=3)
    ax.set_title(f"Strait of Georgia plume box, 2026 (to {s.dropna().index.max():%d %b})")
    S.save(fig, os.path.join(out, "fig_sog_outflow_2026.png"))
    son = {y: J[f"{y}-09-01":f"{y}-11-30"].mean() for y in range(2020, YEAR + 1)}
    jja = {y: J[f"{y}-06-01":f"{y}-08-31"].mean() for y in range(2020, YEAR + 1)}
    F = lib.fraser()["Q"].astype(float)
    mjj = {y: F[f"{y}-05-01":f"{y}-07-31"].mean() for y in range(2020, YEAR + 1)}
    yy = [y for y in jja if np.isfinite(jja[y]) and np.isfinite(mjj[y])]
    f = stats.linregress([mjj[y] for y in yy], [jja[y] for y in yy])
    return {"sog_end": s.dropna().index.max().strftime("%d %b %Y"), "sog_son_2026": round(son[YEAR], 1),
            "sog_son_base": f"{min(son[y] for y in range(2020, 2026)):.1f} to {max(son[y] for y in range(2020, 2026)):.1f}",
            "sog_son_basemean": round(np.mean([son[y] for y in range(2020, 2026)]), 1),
            "sog_fr_r": round(f.rvalue, 2), "sog_fr_n": len(yy), "sog_fr_p": round(f.pvalue, 2),
            "sog_jja_2026": round(jja[YEAR], 1), "sog_jja_2025": round(jja[2025], 1)}


def build(out):
    M = {}
    for f in (fig_fraser, fig_sog_outflow):
        try:
            M.update(f(out))
        except Exception as e:
            print(f"surface {f.__name__}: {type(e).__name__}: {e}")
    return M
