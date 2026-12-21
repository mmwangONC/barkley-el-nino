"""Page 4 - offshore evidence from C-PROOF Line P gliders and the Line P station P4 CTD record.

Diagnostic: depth of the 26.6 kg/m3 potential-density surface (sigma0) and the potential
temperature on it. A heave (isopycnals pushed down by a downwelling or coastal-trapped
wave) deepens the surface without changing the temperature on it; water of a different
origin changes the temperature (spice) on the surface (Bindoff & McDougall 1994 framing).

Density uses EOS-80 at zero pressure with an approximate potential temperature (in situ T
minus 0.04 degC per 1000 dbar, Bryden 1973 magnitude); at the 150-300 m depths of this
surface the error in sigma0 is < 0.005 kg/m3, < 1 m in depth.
"""
import os, glob
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import lib, style as S

YEAR = 2026
S0 = 26.6
P4_LON = -126.67


def sigma0(S, T):
    T = np.asarray(T, float); S = np.asarray(S, float)
    rw = (999.842594 + 6.793952e-2 * T - 9.095290e-3 * T ** 2 + 1.001685e-4 * T ** 3
          - 1.120083e-6 * T ** 4 + 6.536332e-9 * T ** 5)
    A = 8.24493e-1 - 4.0899e-3 * T + 7.6438e-5 * T ** 2 - 8.2467e-7 * T ** 3 + 5.3875e-9 * T ** 4
    B = -5.72466e-3 + 1.0227e-4 * T - 1.6546e-6 * T ** 2
    with np.errstate(invalid="ignore"):
        return rw + A * S + B * np.abs(S) ** 1.5 + 4.8314e-4 * S ** 2 - 1000.0


def _on_surface(sig, z, T):
    ok = np.isfinite(sig) & np.isfinite(z) & np.isfinite(T)
    if ok.sum() < 8 or sig[ok].max() < S0 or sig[ok].min() > S0:
        return np.nan, np.nan
    s, zz, tt = sig[ok], z[ok], T[ok]
    o = np.argsort(s)
    return float(np.interp(S0, s[o], zz[o])), float(np.interp(S0, s[o], tt[o]))


def gliders():
    import xarray as xr
    rows = []
    for f in sorted(glob.glob(os.path.join(lib.DATA, "cproof", "*.nc"))):
        d = xr.open_dataset(f)
        z = d.depth.values
        sig = d.potential_density.values - 1000.0
        T = (d.potential_temperature if "potential_temperature" in d else d.temperature).values
        if sig.shape[0] == len(z):
            sig, T = sig.T, T.T
        zz, tt = zip(*[_on_surface(sig[i], z, T[i]) for i in range(sig.shape[0])])
        zmax = np.array([z[np.isfinite(sig[i])].max() if np.isfinite(sig[i]).any() else 0 for i in range(sig.shape[0])])
        rows.append(pd.DataFrame({"t": pd.to_datetime(d.time.values), "lon": d.longitude.values, "lat": d.latitude.values,
                                  "z": zz, "th": tt, "zmax": zmax, "dep": os.path.basename(f).replace("_grid.nc", "")}))
        d.close()
    if not rows:
        return None
    G = pd.concat(rows).dropna(subset=["z"])
    # Line P corridor, and only profiles that reach 400 m (off the shelf: the surface is then well inside the profile)
    return G[(G.lat > 48.3) & (G.lat < 50.3) & (G.zmax >= 400)]


def p4_casts():
    p = os.path.join(lib.DATA, "linep", "P4_IOS_CTD.csv.gz")
    if not os.path.exists(p):
        return None
    c = pd.read_csv(p, skiprows=[1])
    c["time"] = pd.to_datetime(c["time"]).dt.tz_localize(None)
    c = c.dropna(subset=["sea_water_temperature", "sea_water_practical_salinity", "depth"])
    th = c["sea_water_temperature"] - 0.04 * c["sea_water_pressure"].fillna(c["depth"]) / 1000.0
    c["sig"] = sigma0(c["sea_water_practical_salinity"], th); c["th"] = th
    out = []
    for fn, g in c.groupby("filename"):
        g = g.sort_values("depth")
        zz, tt = _on_surface(g["sig"].values, g["depth"].values, g["th"].values)
        if np.isfinite(zz):
            out.append((g["time"].iloc[0], zz, tt))
    return pd.DataFrame(out, columns=["t", "z", "th"]).set_index("t").sort_index()


def fig_offshore(out):
    G = gliders()
    P = p4_casts()
    if G is None or G.empty:
        return {}
    G["lonb"] = np.floor(G["lon"]) + 0.5
    G["ym"] = G["t"].dt.to_period("M")
    # autumn windows (Sep-Dec) of each year that has Line P glider data
    aut = G[G["t"].dt.month.isin([9, 10, 11, 12]) & (G["lon"] > -135.5)]
    prof = aut.groupby([aut["t"].dt.year, "lonb"])[["z", "th"]].median()
    years = sorted(set(prof.index.get_level_values(0)))
    col = {y: (S.RED if y == YEAR else c) for y, c in zip(years, ["#4393c3", "#92c5de", "#2166ac", "#5aae61"] * 3)}
    fig = plt.figure(figsize=(7.2, 5.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.55, wspace=0.32, left=0.1, right=0.98, top=0.93, bottom=0.1)
    a = fig.add_subplot(gs[0, 0]); b = fig.add_subplot(gs[0, 1]); c = fig.add_subplot(gs[1, :])
    for y in years:
        q = prof.loc[y]
        mo = aut[aut["t"].dt.year == y]["t"]
        lab = f"{y} ({mo.min():%d %b}–{mo.max():%d %b})"
        a.plot(q.index, q["z"], "o-", color=col[y], ms=3.5, lw=1.6 if y == YEAR else 1, label=lab)
        b.plot(q.index, q["th"], "o-", color=col[y], ms=3.5, lw=1.6 if y == YEAR else 1)
    a.set_ylim(285, 155); a.set_xlabel("Longitude (°E)"); a.set_ylabel("Depth of σθ = 26.6 (m)")
    a.set_title("Isopycnal depth, Sep–Dec gliders", loc="left"); a.legend(fontsize=6.5, loc="upper right")
    b.set_xlabel("Longitude (°E)"); b.set_ylabel("θ on σθ = 26.6 (°C)")
    b.set_title("Temperature on that surface", loc="left")
    S.letter(a, "a", dx=-0.22); S.letter(b, "b", dx=-0.22)
    M = {}
    if P is not None and len(P):
        c.plot(P.index, P["z"], "o", color="#7f7f7f", ms=3, label=f"P4 ship CTD casts (n = {len(P)})")
        near = G[(G["lon"] > P4_LON - 0.6) & (G["lon"] < P4_LON + 0.6) & (G["lat"] < 49.0)]
        gm = near.set_index("t")["z"].resample("D").median().dropna()
        c.plot(gm.index, gm.values, "s", color="#4393c3", ms=3, label="gliders within 0.6° of P4 (daily median)")
        g26 = gm[str(YEAR)]
        if len(g26):
            c.plot(g26.index, g26.values, "s", color=S.RED, ms=4, label=f"gliders {YEAR}")
        c.set_ylim(385, 100); c.set_ylabel("Depth of σθ = 26.6 (m)")
        c.set_title("Station P4 (48.65°N 126.67°W): the long record", loc="left"); c.legend(fontsize=6.5, loc="upper left", ncol=3)
        S.letter(c, "c", dx=-0.07)
        # monthly climatology of P4 for context
        mon = P.groupby(P.index.month)["z"].agg(["count", "median", "max"])
        M.update(p4_n=len(P), p4_first=P.index.min().year, p4_last=P.index.max().strftime("%b %Y"),
                 p4_months=", ".join(pd.Timestamp(2001, m, 1).strftime("%b") for m in mon.index[mon["count"] >= 5]),
                 p4_zmax=int(round(P["z"].max())), p4_zmax_date=P["z"].idxmax().strftime("%b %Y"),
                 p4_z_p90=int(round(P["z"].quantile(0.9))))
        if len(g26):
            # compare each 2026 glider month with P4 casts of the same calendar month (+-1 month)
            for mname, mm in (("feb", 2), ("oct", 10)):
                gm_ = g26[g26.index.month == mm]
                if len(gm_):
                    ref = P[P.index.month.isin([(mm - 2) % 12 + 1, mm, mm % 12 + 1])]["z"]
                    M[f"gl_p4_{mname}"] = int(round(gm_.median()))
                    M[f"gl_p4_{mname}_ref"] = int(round(ref.median()))
                    M[f"gl_p4_{mname}_pct"] = int(round(100 * (ref < gm_.median()).mean()))
                    M[f"gl_p4_{mname}_n"] = len(ref)
                    M[f"gl_p4_{mname}_dates"] = f"{gm_.index.min():%d}–{gm_.index.max():%d %b}"
            M["gl_p4_1998"] = int(round(P.loc['1998-01':'1998-02', "z"].max())) if len(P.loc['1998-01':'1998-02']) else None
            M["gl_p4_dec1997"] = int(round(P.loc['1997-12', "z"].max())) if len(P.loc['1997-12']) else None
    S.save(fig, os.path.join(out, "fig_offshore.png"))
    if YEAR in years:
        q26 = prof.loc[YEAR]
        others = prof.drop(index=YEAR, level=0)
        common = [l for l in q26.index if l in others.index.get_level_values(1)]
        d_z = [q26.loc[l, "z"] - others.xs(l, level=1)["z"].mean() for l in common]
        d_t = [q26.loc[l, "th"] - others.xs(l, level=1)["th"].mean() for l in common]
        M.update(gl_years=" and ".join(str(y) for y in years if y != YEAR), gl_nlon=len(common),
                 gl_dz_med=int(round(np.median(d_z))), gl_dz_rng=f"{int(round(min(d_z)))} to {int(round(max(d_z)))}",
                 gl_dth_med=round(float(np.median(d_t)), 2), gl_dth_rng=f"{min(d_t):+.2f} to {max(d_t):+.2f}",
                 gl_lon_w=f"{abs(min(common)):.1f}", gl_lon_e=f"{abs(max(common)):.1f}",
                 gl_2026_dates=f"{aut[aut['t'].dt.year == YEAR]['t'].min():%d %b}–{aut[aut['t'].dt.year == YEAR]['t'].max():%d %b %Y}",
                 gl_ndep=G["dep"].nunique())
    return M


def barkley_isopycnal(out=None, year=2026, base=(2009, 2025), bin_w=0.05):
    """Barkley Canyon upper slope (NCBC, 396 m): heave versus water-mass change in autumn of `year`.
    Daily T, S, sigma-theta and corrected oxygen; the baseline relation of T, S and O2 to sigma-theta is the median in 0.05 kg/m3
    bins over `base`; on-isopycnal anomalies are departures from it (Sep-Dec means), compared with every other autumn."""
    C = lib.scalar("NCBC", "CTD"); O = lib.scalar("NCBC", "OXYSENSOR")
    d = pd.concat([C["temperature[C]"].rename("T"), C["salinity[psu]"].rename("S"), C["sigma_theta[kg/m3]"].rename("sig"),
                   O["oxygen_corrected[ml/l]"].rename("O2")], axis=1).resample("D").mean()
    d = d[(d["sig"] > 25) & (d["sig"] < 27.5) & (d["S"] > 33)]
    b = d.loc[str(base[0]):str(base[1])].dropna(subset=["sig"]).copy()
    bins = np.arange(25.5, 27.5 + bin_w, bin_w)
    b["bin"] = pd.cut(b["sig"], bins)
    med = {v: b.groupby("bin", observed=True)[v].median() for v in ("T", "S", "O2")}

    def iso(q):
        q = q.dropna(subset=["sig"]).copy(); q["bin"] = pd.cut(q["sig"], bins)
        for v in ("T", "S", "O2"):
            q["d" + v] = q[v] - q["bin"].map(med[v]).astype(float)
        return q
    aut = lambda q: q[q.index.month >= 9]
    yrs = {}
    for y in range(base[0], year + 1):
        q = aut(d.loc[str(y)]) if (d.index.year == y).any() else d.iloc[:0]
        if q["sig"].notna().sum() >= 30:
            q = iso(q)
            yrs[y] = (q["dT"].mean(), q["dO2"].mean() if q["O2"].notna().sum() >= 30 else np.nan)
    Y = pd.DataFrame(yrs, index=["dT", "dO2"]).T
    oth = Y.drop(index=year, errors="ignore")
    nov = lambda q: q[q.index.month == 11]
    a, bb = nov(d.loc[str(year)]), nov(b)
    o2 = Y["dO2"].dropna()
    if out:
        ba = b; ya = aut(d.loc[str(year)]).dropna(subset=["sig"])
        fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.9), gridspec_kw=dict(wspace=0.45, width_ratios=[1, 1, 1.1]))
        for ax, v, lab in ((axs[0], "T", "Temperature (°C)"), (axs[1], "O2", "Oxygen (mL/L)")):
            ax.plot(ba["sig"], ba[v], ".", ms=1.5, color=S.BAND, label=f"{base[0]}–{base[1]}, all days")
            mm = med[v]; ax.plot([iv.mid for iv in mm.index], mm.values, color=S.CLIM, lw=1, label="median relation")
            ax.plot(ya["sig"], ya[v], ".", ms=3, color=S.RED, label=f"Sep–Dec {year}")
            ax.set_xlabel("σθ (kg/m³)"); ax.set_ylabel(lab); ax.set_xlim(26.3, 27.0)
        axs[0].set_title("(a) Temperature on density", fontsize=8.5, loc="left"); axs[0].legend(fontsize=6, markerscale=3, loc="lower left")
        axs[1].set_title("(b) Oxygen on density", fontsize=8.5, loc="left")
        c = axs[2]
        c.bar(o2.index, o2.values, color=[S.RED if y_ == year else S.BLUE for y_ in o2.index], width=0.7)
        c.axhline(0, color=S.GREY, lw=0.6); c.set_ylabel("On-density O₂ anomaly (mL/L)")
        c.set_title("(c) Sep–Dec, each year", fontsize=8.5, loc="left"); c.tick_params(axis="x", labelsize=6.5, rotation=90)
        fig.subplots_adjust(bottom=0.22, left=0.08, right=0.98)
        S.save(fig, os.path.join(out, "fig_barkley_iso.png"))
    f2 = lambda v: f"{v:+.2f}".replace("-", "−")
    return {"bk_T_nov": f"{a['T'].mean():.2f}", "bk_T_nov_base": f"{bb['T'].mean():.2f}", "bk_dT_nov": f"{a['T'].mean() - bb['T'].mean():.1f}",
            "bk_dsig_nov": f"{bb['sig'].mean() - a['sig'].mean():.2f}",
            "bk_O2_nov": f"{a['O2'].mean():.2f}", "bk_O2_nov_base": f"{bb['O2'].mean():.2f}", "bk_dO2_nov": f2(a['O2'].mean() - bb['O2'].mean()),
            "bk_iso_dT": f2(Y.loc[year, "dT"]), "bk_iso_dT_rng": f"{f2(oth['dT'].min())} to {f2(oth['dT'].max())}",
            "bk_iso_dO2": f2(Y.loc[year, "dO2"]), "bk_iso_dO2_rng": f"{f2(oth['dO2'].dropna().min())} to {f2(oth['dO2'].dropna().max())}",
            "bk_iso_dO2_rank": int((o2 <= o2[year]).sum()), "bk_iso_n": len(o2)}


def build(out):
    M = {}
    try:
        M.update(fig_offshore(out))
    except Exception as e:
        print(f"offshore: {type(e).__name__}: {e}")
    try:
        M.update(barkley_isopycnal(out))
    except Exception as e:
        print(f"barkley isopycnal: {type(e).__name__}: {e}")
    return M
