"""Drivers page - the daily cycle of surface vorticity over the Fraser plume: sea breeze (S1) or tide (K1)?

After Payandeh et al. (2023, J. Geophys. Res. Oceans 128, e2023JC019914), who found in hourly HF-radar maps of the
Southern California Bight that normalized vorticity zeta/f and eddy formation peak at the solar-day frequency S1
(24.000 h) rather than at the diurnal tide K1 (23.934 h), pointing to the sea breeze. The two frequencies differ by
one cycle per year, so they are separated by a least-squares harmonic fit over many years.

Method: SOGCS hourly totals (cm/s) on their ~1 km grid, 2016 onward (the earlier grid differs). In each month the
cells are snapped to a regular grid and zeta = dv/dx - du/dy is computed by centred differences where the four
neighbours exist. zeta/f (f at 49.1 N) and the along- and cross-strait velocity are averaged over the Fraser-plume
box (lib.SOG_BOX; at least MIN_CELLS cells). A harmonic fit with the tidal constituents, S1 and the annual and
semi-annual cycles gives the record-long amplitudes. For the seasons, the tide fitted without S1 is removed and
the residual is averaged by hour of the solar day, May-September and November-March, with the Sand Heads
cross-strait wind (towards 35 deg T, the direction of the summer afternoon sea breeze) treated the same way.
"""
import os, glob
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import lib, style as S

Y0 = 2016
MIN_CELLS = 10
F = 2 * 7.2921e-5 * np.sin(np.deg2rad(49.1))
CONST = {"M2": 12.4206012, "S2": 12.0, "N2": 12.65834751, "K2": 11.96723606, "M4": 6.210300601,
         "K1": 23.93447213, "O1": 25.81933871, "P1": 24.06588766, "Q1": 26.868350,
         "Sa": 8765.8128, "Ssa": 4382.9064}
SHOW = ["K1", "S1", "P1", "O1", "M2", "S2"]
SUMMER, WINTER = (5, 6, 7, 8, 9), (11, 12, 1, 2, 3)


def box_series():
    cpath = os.path.join(lib.CACHE, "SOGCS_box_vort.pkl")
    files = [f for f in sorted(glob.glob(os.path.join(lib.DATA, "radar", "SOGCS", "*.npz")))
             if int(os.path.basename(f)[:4]) >= Y0]
    stamp = str(sum(os.path.getmtime(f) for f in files))
    if os.path.exists(cpath) and os.path.exists(cpath + ".stamp") and open(cpath + ".stamp").read() == stamp:
        return pd.read_pickle(cpath)
    b = lib.SOG_BOX
    rows = []
    for f in files:
        z = np.load(f)
        lon, lat = z["lon"].astype(float), z["lat"].astype(float)
        sel = (lat >= b["lat"][0] - 0.03) & (lat <= b["lat"][1] + 0.03) & (lon >= b["lon"][0] - 0.04) & (lon <= b["lon"][1] + 0.04)
        if sel.sum() < 20:
            continue
        lon, lat = lon[sel], lat[sel]
        U, V = z["u"][:, sel].astype(float), z["v"][:, sel].astype(float)
        dl = np.diff(np.unique(np.round(lon, 3))); dlon = np.median(dl[dl > 0.005])
        dp = np.diff(np.unique(np.round(lat, 3))); dlat = np.median(dp[dp > 0.004])
        i = np.round((lon - lon.min()) / dlon).astype(int); j = np.round((lat - lat.min()) / dlat).astype(int)
        nt, ny, nx = U.shape[0], j.max() + 1, i.max() + 1
        Ug = np.full((nt, ny, nx), np.nan); Vg = Ug.copy()
        Ug[:, j, i] = U; Vg[:, j, i] = V
        dx = dlon * 111.32e3 * np.cos(np.deg2rad(49.1)); dy = dlat * 111.32e3
        zeta = np.full_like(Ug, np.nan)
        zeta[:, 1:-1, 1:-1] = ((Vg[:, 1:-1, 2:] - Vg[:, 1:-1, :-2]) / (2 * dx) - (Ug[:, 2:, 1:-1] - Ug[:, :-2, 1:-1]) / (2 * dy)) / 100.0
        glon = lon.min() + np.arange(nx) * dlon; glat = lat.min() + np.arange(ny) * dlat
        inb = ((glat[:, None] >= b["lat"][0]) & (glat[:, None] <= b["lat"][1]) & (glon[None, :] >= b["lon"][0]) & (glon[None, :] <= b["lon"][1]))
        zb = zeta[:, inb]; n = np.isfinite(zb).sum(axis=1)
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                zm = np.nanmean(zb, axis=1) / F
                um = np.nanmean(Ug[:, inb], axis=1); vm = np.nanmean(Vg[:, inb], axis=1)
        zm[n < MIN_CELLS] = np.nan
        rows.append(pd.DataFrame({"zf": zm, "u": um, "v": vm, "n": n}, index=pd.to_datetime(z["times"])))
    df = pd.concat(rows).sort_index()
    df = df[~df.index.duplicated()].resample("h").mean()
    df["along"] = lib.along(df["u"], df["v"], lib.SOG_AXIS)
    ang = np.deg2rad(lib.SOG_AXIS + 90.0)
    df["cross"] = df["u"] * np.sin(ang) + df["v"] * np.cos(ang)
    df.to_pickle(cpath); open(cpath + ".stamp", "w").write(stamp)
    return df


def design(idx, const):
    t = ((idx - pd.Timestamp("2016-01-01")) / pd.Timedelta(hours=1)).values
    cols = [np.ones(len(t))]
    for P in const.values():
        w = 2 * np.pi / P * t
        cols += [np.cos(w), np.sin(w)]
    return np.column_stack(cols)


def harm(s, const):
    ok = s.notna().values
    X = design(s.index, const)
    beta, *_ = np.linalg.lstsq(X[ok], s.values[ok], rcond=None)
    amp = {k: float(np.hypot(beta[1 + 2 * m], beta[2 + 2 * m])) for m, k in enumerate(const)}
    return amp, X @ beta, beta


def solar_cycle(s, months):
    """Mean by hour of the local solar day (UTC - 8.22 h at 123.3 W); returns hourly composite and S1 amplitude."""
    x = s[s.index.month.isin(months)].dropna()
    hloc = ((x.index.hour + x.index.minute / 60.0) - 123.3 / 15.0) % 24
    comp = x.groupby(np.floor(hloc).astype(int)).mean().reindex(range(24))
    comp = comp - comp.mean()
    w = 2 * np.pi * np.arange(24) / 24
    c = np.nanmean(comp.values * np.cos(w)) * 2; d = np.nanmean(comp.values * np.sin(w)) * 2
    peak = (np.degrees(np.arctan2(d, c)) / 15.0) % 24
    return comp, float(np.hypot(c, d)), float(peak)


def build(figdir):
    df = box_series()
    out = {"vk_years": f"{df['zf'].first_valid_index().year}–{df['zf'].last_valid_index().year}",
           "vk_nhours": int(df["zf"].notna().sum())}
    allc = dict(CONST); allc["S1"] = 24.0
    amps = {}
    for var in ["zf", "along", "cross"]:
        a, _, _ = harm(df[var], allc); amps[var] = a
        for k in SHOW:
            out[f"vk_{var}_{k}"] = round(a[k], 3 if var == "zf" else 2)
        out[f"vk_{var}_s1k1"] = round(a["S1"] / a["K1"], 2)
    # seasonal: remove tides fitted without S1, composite the residual by solar hour
    res = {}
    for var in ["zf", "along", "cross"]:
        _, fit, beta = harm(df[var], CONST)
        r = df[var] - (fit - beta[0])
        res[var] = r
    W = lib.sandheads_wind()
    th = np.deg2rad(W["WDIR"])
    ue, vn = -W["WSPD"] * np.sin(th), -W["WSPD"] * np.cos(th)
    wa = lib.along(ue, vn, lib.SOG_AXIS + 90.0)[df.index[0]:df.index[-1]]   # cross-strait, towards the mainland (35 deg T)
    comps = {}
    for sname, months in (("summer", SUMMER), ("winter", WINTER)):
        for var, s in (("zf", res["zf"]), ("along", res["along"]), ("cross", res["cross"]), ("wind", wa)):
            comp, amp, peak = solar_cycle(s, months)
            comps[(sname, var)] = comp
            out[f"vk_{sname}_{var}_amp"] = f"{amp:.3f}" if var == "zf" else f"{amp:.2f}"
            out[f"vk_{sname}_{var}_peak"] = int(round(peak)) % 24
    out["vk_zf_ratio_sw"] = round(float(out["vk_summer_zf_amp"]) / float(out["vk_winter_zf_amp"]), 1)
    # leakage check: K1 harmonic of the de-tided residual within each season
    for sname, months in (("summer", SUMMER), ("winter", WINTER)):
        x = res["zf"][res["zf"].index.month.isin(months)]
        a, _, _ = harm(x, {"K1": CONST["K1"]})
        out[f"vk_{sname}_zf_k1res"] = f"{a['K1']:.3f}"

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    xs = np.arange(len(SHOW))
    for m, (var, lab, col) in enumerate([("zf", "ζ/f (×10, dimensionless)", S.PURPLE), ("along", "along-strait (cm/s)", S.BLUE),
                                        ("cross", "cross-strait (cm/s)", S.GREEN)]):
        vals = [amps[var][k] * (10 if var == "zf" else 1) for k in SHOW]
        ax[0].bar(xs + (m - 1) * 0.27, vals, 0.27, color=col, label=lab)
    ax[0].set_xticks(xs); ax[0].set_xticklabels(SHOW); ax[0].set_ylabel("amplitude")
    ax[0].set_title(f"(a) Harmonic amplitudes, Fraser-plume box, {out['vk_years']}", fontsize=9, loc="left"); ax[0].legend(fontsize=7)
    h = np.arange(24)
    for sname, ls in (("summer", "-"), ("winter", "--")):
        ax[1].plot(h, comps[(sname, "zf")], ls, color=S.PURPLE, lw=1.4,
                   label=f"{'May–Sep' if sname == 'summer' else 'Nov–Mar'}: S1 amplitude {out[f'vk_{sname}_zf_amp']}")
        ax[2].plot(h, comps[(sname, "wind")], ls, color=S.ORANGE, lw=1.4,
                   label=f"{'May–Sep' if sname == 'summer' else 'Nov–Mar'}: {out[f'vk_{sname}_wind_amp']} m/s")
    ax[1].axhline(0, color="0.7", lw=0.6); ax[2].axhline(0, color="0.7", lw=0.6)
    ax[1].set_title("(b) De-tided ζ/f by hour of the solar day", fontsize=9, loc="left"); ax[1].legend(fontsize=7)
    ax[2].set_title("(c) Sand Heads cross-strait wind by solar hour", fontsize=9, loc="left"); ax[2].legend(fontsize=7)
    for a_ in ax[1:]:
        a_.set_xlabel("local solar hour"); a_.set_xticks(range(0, 25, 6))
    ax[1].set_ylabel("ζ/f anomaly"); ax[2].set_ylabel("m/s (towards the mainland +)")
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "fig_vorticity_s1k1.png"), dpi=150)
    plt.close(fig)
    lib.save_metrics("drivers", out)
    return out
