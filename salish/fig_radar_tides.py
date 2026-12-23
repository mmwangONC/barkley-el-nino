"""Data page - stability of the radar records: tidal ellipses year by year.

Method after Huang et al. (2025, Remote Sens. 17, 1781): harmonic analysis of the hourly
total currents of each grid cell, separately for each calendar year (and for January-March and
July-September), and the relative deviation of the M2 and K1 ellipse major axes from that
cell's median over all years. The physical tide changes little from year to year (the 18.6-year
nodal modulation, about +-3.7 % for M2 and +-11 % for K1, is removed with the standard nodal
factors), so a year-to-year jump that is large, confined to one network and not shared by M2
and K1 points to the instrument (antenna pattern, site changes, processing) rather than to the
ocean. Seasonal differences (Jan-Mar vs Jul-Sep) include stratification effects.

Least squares on u + i v with mean, M2, S2, N2, K1, O1 and P1 for annual fits; P1 is dropped
for the 3-month fits, where it cannot be separated from K1. A cell-year needs >= 4000 valid
hours (annual) or >= 1500 (3-month). Cells are matched across months by rounded position.
The SOGCS grid changed between 2015 and 2016 and positions jitter in the fourth decimal, so
cell fits are averaged in common bins of 0.027 deg longitude x 0.018 deg latitude (about 2 km)
before years are compared. Only bins with a valid fit in at least 80 % of the network's years are
used ("core bins").
"""
import os, glob
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import lib, style as S

FREQ = {"M2": 1.9322736, "S2": 2.0, "N2": 1.8959820, "K1": 1.0027379, "O1": 0.9295357, "P1": 0.9972621}  # cycles/day
NET = {"SOGCS": "Strait of Georgia (SOGCS, 25 MHz)", "JFCS": "Juan de Fuca (JFCS, 16 MHz)"}
MIN_YEAR_H, MIN_SEAS_H, CORE_FRAC = 4000, 1500, 0.8


def nodal_f(year):
    """Nodal amplitude factors (Schureman) for M2 and K1 at mid-year."""
    t = (pd.Timestamp(f"{year}-07-02") - pd.Timestamp("1900-01-01")).days / 36525.0
    N = np.deg2rad((259.157 - 1934.142 * t) % 360)   # longitude of the moon's ascending node
    fM2 = 1.0004 - 0.0373 * np.cos(N) + 0.0002 * np.cos(2 * N)
    fK1 = 1.0060 + 0.1150 * np.cos(N) - 0.0088 * np.cos(2 * N) + 0.0006 * np.cos(3 * N)
    return fM2, fK1


def _design(t, names):
    h = (t - np.datetime64("2000-01-01T00:00")) / np.timedelta64(1, "h")
    cols = [np.ones_like(h)]
    for k in names:
        w = 2 * np.pi * FREQ[k] / 24.0
        cols += [np.cos(w * h), np.sin(w * h)]
    return np.array(cols).T


def _accumulate(tag):
    """Normal equations per (cell, period). period = year, or (year, 'JFM'/'JAS')."""
    acc = {}
    for f in lib.radar_months(tag):
        z = np.load(f)
        t = pd.to_datetime(z["times"]).values.astype("datetime64[h]")
        keys = list(zip(np.round(z["lon"], 4).tolist(), np.round(z["lat"], 4).tolist()))
        U, V = z["u"].astype(float), z["v"].astype(float)
        M = np.isfinite(U) & np.isfinite(V)
        W = np.where(M, U + 1j * V, 0)
        yr = int(str(t[0])[:4]); mo = int(str(t[0])[5:7])
        periods = [(yr, "ANN", list(FREQ))]
        if mo in (1, 2, 3): periods.append((yr, "JFM", [k for k in FREQ if k != "P1"]))
        if mo in (7, 8, 9): periods.append((yr, "JAS", [k for k in FREQ if k != "P1"]))
        for y, per, names in periods:
            A = _design(t, names)
            AtA = np.einsum("tc,ti,tj->cij", M.astype(float), A, A)
            AtZ = np.einsum("ti,tc->ci", A, W)
            n = M.sum(axis=0)
            for c, key in enumerate(keys):
                if n[c] == 0: continue
                d = acc.setdefault((y, per), {})
                if key in d:
                    d[key][0] += AtA[c]; d[key][1] += AtZ[c]; d[key][2] += n[c]
                else:
                    d[key] = [AtA[c].copy(), AtZ[c].copy(), int(n[c])]
    return acc


def _major(x, names, k):
    i = 1 + 2 * names.index(k)
    a, b = x[i], x[i + 1]
    return abs((a - 1j * b) / 2) + abs((a + 1j * b) / 2)


def fits(tag):
    cpath = os.path.join(lib.CACHE, f"tides_{tag}.pkl")
    files = lib.radar_months(tag)
    stamp = str(sum(os.path.getmtime(f) for f in files))
    if os.path.exists(cpath) and open(cpath + ".stamp").read() == stamp:
        return pd.read_pickle(cpath)
    rows = []
    for (y, per), d in _accumulate(tag).items():
        names = list(FREQ) if per == "ANN" else [k for k in FREQ if k != "P1"]
        nmin = MIN_YEAR_H if per == "ANN" else MIN_SEAS_H
        fM2, fK1 = nodal_f(y)
        for (lo, la), (AtA, AtZ, n) in d.items():
            if n < nmin: continue
            try:
                x = np.linalg.solve(AtA, AtZ)
            except np.linalg.LinAlgError:
                continue
            rows.append(dict(year=y, per=per, lon=lo, lat=la, n=n,
                             M2=_major(x, names, "M2") / fM2, K1=_major(x, names, "K1") / fK1))
    df = pd.DataFrame(rows)
    df.to_pickle(cpath); open(cpath + ".stamp", "w").write(stamp)
    return df


BIN_LON, BIN_LAT = 0.027, 0.018


def binned(df):
    d = df.copy()
    d["lon"] = (np.floor(d.lon / BIN_LON) + 0.5) * BIN_LON
    d["lat"] = (np.floor(d.lat / BIN_LAT) + 0.5) * BIN_LAT
    return d.groupby(["year", "per", "lon", "lat"], as_index=False)[["M2", "K1", "n"]].mean()


def core(df):
    ann = df[df.per == "ANN"].copy()
    ny = ann.year.nunique()
    cnt = ann.groupby(["lon", "lat"]).year.nunique()
    keep = cnt[cnt >= CORE_FRAC * ny].index
    ann = ann.set_index(["lon", "lat"]).loc[keep].reset_index()
    for k in ("M2", "K1"):
        med = ann.groupby(["lon", "lat"])[k].transform("median")
        ann[k + "dev"] = 100 * (ann[k] / med - 1)
    return ann, len(keep)


def build(figdir):
    out = {}
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.6), gridspec_kw=dict(width_ratios=[1.35, 1]))
    for r, tag in enumerate(("SOGCS", "JFCS")):
        df = binned(fits(tag))
        ann, ncore = core(df)
        p = "tt_sog" if tag == "SOGCS" else "tt_jdf"
        years = sorted(ann.year.unique())
        g = ann.groupby("year")
        m2 = g.M2dev.median(); k1 = g.K1dev.median()
        big = g.M2dev.apply(lambda s: 100 * (s.abs() > 15).mean())
        a = ax[r, 0]
        a.boxplot([ann.loc[ann.year == y, "M2dev"] for y in years], positions=np.arange(len(years)) - 0.18, widths=0.3,
                  showfliers=False, patch_artist=True, boxprops=dict(facecolor="#6baed6", lw=0.6), medianprops=dict(color="k"))
        a.boxplot([ann.loc[ann.year == y, "K1dev"] for y in years], positions=np.arange(len(years)) + 0.18, widths=0.3,
                  showfliers=False, patch_artist=True, boxprops=dict(facecolor="#fdae6b", lw=0.6), medianprops=dict(color="k"))
        a.axhspan(-15, 15, color="0.92", zorder=0)
        a.axhline(0, color="0.4", lw=0.6)
        a.set_xticks(range(len(years))); a.set_xticklabels([str(y)[2:] for y in years])
        a.set_ylabel("deviation from cell median (%)")
        a.set_title(f"({'ab'[r]}) {NET[tag]}: {ncore} core bins (~2 km)", loc="left", fontsize=10)
        if r == 0:
            a.plot([], [], "s", color="#6baed6", label="M2 major axis"); a.plot([], [], "s", color="#fdae6b", label="K1 major axis")
            a.legend(fontsize=8, loc="lower right")
        # seasonal: JAS vs JFM, same year, same cells
        s = df[df.per.isin(["JFM", "JAS"])].pivot_table(index=["lon", "lat", "year"], columns="per", values="M2").dropna()
        ck = set(map(tuple, ann[["lon", "lat"]].drop_duplicates().values))
        s = s[[(i[0], i[1]) in ck for i in s.index]]
        rs = 100 * (s.JAS / s.JFM - 1)
        sy = rs.groupby(level="year").median()
        a2 = ax[r, 1]
        a2.bar(sy.index, sy.values, color="#74c476", width=0.7)
        a2.axhline(0, color="0.4", lw=0.6)
        a2.set_title(f"({'cd'[r]}) M2 major axis, Jul–Sep vs Jan–Mar of the same year", loc="left", fontsize=10)
        a2.set_ylabel("median difference (%)")
        # metrics
        out[f"{p}_ncore"] = int(ncore)
        out[f"{p}_years"] = f"{years[0]}–{years[-1]}"
        out[f"{p}_m2_med"] = round(float(ann.M2.median()), 1)
        out[f"{p}_k1_med"] = round(float(ann.K1.median()), 1)
        out[f"{p}_m2dev_rng"] = f"{m2.min():+.0f} to {m2.max():+.0f}"
        out[f"{p}_k1dev_rng"] = f"{k1.min():+.0f} to {k1.max():+.0f}"
        out[f"{p}_seas_rng"] = f"{sy.min():+.0f} to {sy.max():+.0f}"
        out[f"{p}_seas_med"] = round(float(rs.median()), 1)
        for y in years:
            out[f"{p}_m2dev_{y}"] = round(float(m2[y]), 1)
            out[f"{p}_k1dev_{y}"] = round(float(k1[y]), 1)
            out[f"{p}_big_{y}"] = round(float(big[y]), 0)
        lib.save_metrics("data", {k: v for k, v in out.items() if k.startswith(p)})
        ann.to_csv(os.path.join(lib.CACHE, f"tides_{tag}_core.csv"), index=False)
    fig.suptitle("Tidal ellipses year by year: M2 and K1 major axes of the hourly radar currents (nodal factors removed)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "fig_radar_tides.png"), dpi=150)
    plt.close(fig)
    return out
