"""Page 3 - surface and deep: the Juan de Fuca two-layer exchange from HF radar (surface)
and the AS04 / JF2C Nortek 2 MHz profilers near the bottom."""
import os, glob
import numpy as np, pandas as pd, xarray as xr
import matplotlib.pyplot as plt, matplotlib.dates as mdates
from scipy import signal, stats
import lib, style as S

LOCS = {"AS04": S.GREEN, "JF2C": S.PURPLE}


def adcp_hourly(loc):
    """Hourly along-channel velocity (cm/s, + seaward 288.4 T) per bin, and true bin depths.
    Bin depth = instrument depth from its pressure sensor minus the bin's range (upward-looking).
    ONC's binmap_depth in these files is the nominal site depth (116 m at AS04) minus range, which
    places the bins ~12 m too deep because the profiler sits ~12 m above the bottom; we use the pressure."""
    fs = sorted(glob.glob(os.path.join(lib.DATA, "adcp", loc, "*.nc")))
    if not fs:
        return None
    parts, P, T = [], [], []
    for f in fs:
        with xr.open_dataset(f) as ds:
            if "bin" not in ds.dims:
                continue
            u, v = ds["u"].values * 100, ds["v"].values * 100          # m/s -> cm/s, (bin, time)
            t = pd.to_datetime(ds["time"].values)
            a = lib.along(u, v, lib.JDF_AXIS)
            parts.append(pd.DataFrame(a.T, index=t, columns=np.arange(1, a.shape[0] + 1)))
            P.append(pd.Series(ds["pressure"].values, index=t))
            T.append(pd.Series(ds["temperature"].values, index=t))
    A = pd.concat(parts).sort_index(); A = A[~A.index.duplicated()]
    P = pd.concat(P).sort_index(); P = P[~P.index.duplicated()]
    T = pd.concat(T).sort_index(); T = T[~T.index.duplicated()]
    A = A.where(A.abs() < 300)
    nb = A.shape[1]
    # Bin 1 is the bin farthest from the upward-looking transducer (ONC's binmap_depth = site depth - range,
    # sorted ascending), so its range is the largest.
    rng = (0.206 + 0.5 * (np.arange(nb) + 0.5))[::-1]      # blanking + bin-centre range (m), bin 1 first
    zdep = float(P.median()) * 0.99 - rng                   # ~ depth (m) of each bin centre (shallow -> deep)
    return A.resample("h").mean(), zdep, P.resample("h").mean(), T.resample("h").mean()


def subtidal(df):
    return df.apply(lambda c: lib.daily(lib.godin(c)))


def build(out):
    M = {}
    S_h = lib.jdf_outflow_hourly("box")["along"]
    surf = lib.subtidal_daily(S_h)
    D = {}
    for loc in LOCS:
        r = adcp_hourly(loc)
        if r is None:
            continue
        A, z, P, T = r
        D[loc] = dict(A=A, z=z, sub=subtidal(A), mean_sub=lib.daily(lib.godin(A.mean(axis=1))), P=P, T=T, h=A.mean(axis=1))
    if len(D) < 2:
        print("twolayer: ADCP missing"); return M
    DEPLOY = pd.Timestamp("2025-11-01")   # the 2025-26 deployment; earlier deployments are analysed separately
    t0 = max([DEPLOY] + [D[k]["mean_sub"].dropna().index.min() for k in D]); t1 = min(D[k]["mean_sub"].dropna().index.max() for k in D)
    per = slice(t0, t1)
    for loc in D:                       # bin depths from THIS deployment's pressure (deployments differ by up to ~12 m)
        Pp = D[loc]["P"][per]; nb = D[loc]["A"].shape[1]
        D[loc]["z"] = float(Pp.median()) * 0.99 - (0.206 + 0.5 * (np.arange(nb) + 0.5))[::-1]
        D[loc]["P_all"] = D[loc]["P"]; D[loc]["P"] = Pp
    M.update(tl_start=t0.strftime("%d %b %Y"), tl_end=t1.strftime("%d %b %Y"), tl_ndays=int((t1 - t0).days) + 1)

    # ---------------- figure 1: the two-layer exchange
    fig = plt.figure(figsize=(7.2, 5.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1], width_ratios=[1, 1, 1], hspace=0.45, wspace=0.45)
    a = fig.add_subplot(gs[0, :])
    a.plot(surf[per].index, surf[per], color=S.BLUE, lw=1.1, label="surface (HF radar box)")
    for loc, col in LOCS.items():
        s = D[loc]["mean_sub"][per]
        a.plot(s.index, s, color=col, lw=1.1, label=f"{loc} ≈ {D[loc]['z'].mean():.0f} m")
    a.axhline(0, color=S.GREY, lw=0.6); a.set_ylabel("Subtidal along-channel\n(cm/s, + seaward)")
    a.set_ylim(top=a.get_ylim()[1] + 12); a.legend(loc="upper left", ncol=3, fontsize=7); a.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    a.set_title(f"Daily subtidal along-channel flow, {t0:%d %b %Y} – {t1:%d %b %Y}"); S.letter(a, "a", dx=-0.05)
    # b: mean profile
    b = fig.add_subplot(gs[1, 0])
    # one point per level: the three levels are at different sites (AS04 and JF2C are ~60 km apart), so no profile line is drawn
    b.errorbar(surf[per].mean(), 0.5, xerr=surf[per].std(), fmt="o", color=S.BLUE, ms=5, capsize=3, lw=1.2)
    b.annotate("surface", (surf[per].mean(), 0.5), xytext=(0, -12), textcoords="offset points", ha="center", fontsize=7, color=S.BLUE)
    prof = {}
    for loc, col in LOCS.items():
        h = D[loc]["mean_sub"][per]
        zc = float(np.mean(D[loc]["z"]))
        b.errorbar(h.mean(), zc, xerr=h.std(), fmt="o", color=col, ms=5, capsize=3, lw=1.2)
        b.annotate(loc, (h.mean(), zc), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7, color=col)
        sb = D[loc]["sub"][per]
        prof[loc] = (float(sb.mean().mean()), float(sb.std().mean()), float((h < 0).mean()))
    b.axvline(0, color=S.GREY, lw=0.6); b.set_ylim(200, -20); b.set_ylabel("Depth (m)"); b.set_xlabel("Mean ± SD (cm/s, + seaward)")
    b.set_title("Mean at each level", fontsize=10); S.letter(b, "b", dx=-0.25)
    # c: fraction of landward days per level
    c = fig.add_subplot(gs[1, 1])
    labs = ["surface"] + list(LOCS); fr = [float((surf[per] < 0).mean())] + [prof[k][2] for k in LOCS]
    c.barh(labs, np.array(fr) * 100, color=[S.BLUE] + list(LOCS.values())); c.invert_yaxis()
    c.set_xlabel("Days with landward flow (%)"); c.set_xlim(0, 100); c.set_title("Landward days", fontsize=10); S.letter(c, "c", dx=-0.35)
    # d: shear across the interface layer, AS04 vs JF2C daily
    d = fig.add_subplot(gs[1, 2])
    x = D["JF2C"]["mean_sub"][per]; y = surf[per]
    ok = pd.concat([x, y], axis=1).dropna()
    rr = ok.corr().iloc[0, 1]
    d.plot(ok.iloc[:, 0], ok.iloc[:, 1], ".", color=S.GREY, ms=3)
    d.axhline(0, color=S.GREY, lw=0.6); d.axvline(0, color=S.GREY, lw=0.6)
    d.set_xlabel("JF2C (cm/s)"); d.set_ylabel("Surface (cm/s)"); d.set_title(f"Same day, r = {rr:.2f}", fontsize=10); S.letter(d, "d", dx=-0.3)
    S.save(fig, os.path.join(out, "fig_jdf_twolayer.png"))
    M.update(tl_surf_mean=round(float(surf[per].mean()), 1), tl_surf_land=round(fr[0] * 100),
             tl_as04_mean=round(prof["AS04"][0], 1), tl_jf2c_mean=round(prof["JF2C"][0], 1),
             tl_as04_land=round(prof["AS04"][2] * 100), tl_jf2c_land=round(prof["JF2C"][2] * 100),
             tl_as04_z=f"{D['AS04']['z'].min():.0f}–{D['AS04']['z'].max():.0f}", tl_jf2c_z=f"{D['JF2C']['z'].min():.0f}–{D['JF2C']['z'].max():.0f}",
             tl_as04_p=round(float(D["AS04"]["P"].median()), 1), tl_jf2c_p=round(float(D["JF2C"]["P"].median()), 1),
             tl_r_surf_jf2c=round(rr, 2))
    # bin gradient inside AS04 (does the zero crossing sit inside its 10 m range?)
    mu = D["AS04"]["sub"][per].mean()
    M.update(tl_as04_top=round(float(mu.iloc[0]), 1), tl_as04_bot=round(float(mu.iloc[-1]), 1))
    mj = D["JF2C"]["sub"][per].mean()
    za, ua, zj, uj = D["AS04"]["z"][-1], float(mu.iloc[-1]), D["JF2C"]["z"][0], float(mj.iloc[0])
    M["tl_interface"] = round(za + ua / (ua - uj) * (zj - za)) if ua > 0 > uj else None
    M.update(tl_jf2c_top=round(uj, 1), tl_jf2c_bot=round(float(mj.iloc[-1]), 1))

    # ---------------- figure 2: lagged coupling with each other and with the remote wind
    W = lib.ndbc("46087")
    tau = lib.wind_stress(W["WSPD"], W["WDIR"], 340.0).resample("h").mean()   # + = poleward = downwelling-favourable
    wind = lib.daily(lib.godin(tau)) * 100                                        # 0.01 N/m2 units
    ser = {"surface": surf, "AS04": D["AS04"]["mean_sub"], "JF2C": D["JF2C"]["mean_sub"], "wind": wind}
    pairs = [("wind", "surface"), ("wind", "AS04"), ("wind", "JF2C"), ("surface", "JF2C")]
    lags = np.arange(-10, 11)
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    best = {}
    cols = [S.BLUE, S.GREEN, S.PURPLE, S.GREY]
    for (p, q), col in zip(pairs, cols):
        x, y = ser[p][per], ser[q][per]
        rs = [x.shift(L).corr(y) for L in lags]          # x leads y by L days
        ax.plot(lags, rs, "-o", ms=3, color=col, label=f"{p} → {q}")
        i = int(np.nanargmax(np.abs(rs))); best[(p, q)] = (int(lags[i]), float(rs[i]))
    n = int(pd.concat([ser["surface"][per], ser["JF2C"][per]], axis=1).dropna().shape[0])
    r1 = pd.concat([ser["surface"][per], ser["surface"][per].shift(1)], axis=1).dropna().corr().iloc[0, 1]
    neff = n * (1 - r1 ** 2) / (1 + r1 ** 2)
    rcrit = 1.96 / np.sqrt(max(neff - 3, 1))
    ax.axhspan(-rcrit, rcrit, color=S.BAND, alpha=0.6, lw=0)
    ax.axhline(0, color=S.GREY, lw=0.6); ax.axvline(0, color=S.GREY, lw=0.6)
    ax.set_xlabel("Lag (days; positive = first series leads)"); ax.set_ylabel("Correlation r")
    ax.legend(loc="lower left", ncol=2)
    ax.set_title(f"Lagged correlation of daily subtidal series, {t0:%b %Y}–{t1:%b %Y}; grey: |r| below 95 % (N_eff ≈ {neff:.0f})")
    S.save(fig, os.path.join(out, "fig_jdf_coupling.png"))
    for (p, q), (L, r) in best.items():
        M[f"cp_{p}_{q}_lag"] = L; M[f"cp_{p}_{q}_r"] = round(r, 2)
    M.update(cp_neff=round(neff), cp_rcrit=round(rcrit, 2))

    # ---------------- figure 3: spring-neap (redo of report Fig 7 with the 2026 profilers)
    def env(h):
        hp = h - lib.godin(h)
        return lib.daily(np.sqrt((hp ** 2).rolling(25, center=True, min_periods=18).mean()))
    sos = signal.butter(3, [1 / 22, 1 / 9], btype="band", fs=1.0, output="sos")
    def bp(s):
        s = s.interpolate(limit=3).dropna()
        return pd.Series(signal.sosfiltfilt(sos, s.values - s.mean()), index=s.index)
    lev = {"surface (radar)": (S_h, surf, S.BLUE), "AS04": (D["AS04"]["h"], D["AS04"]["mean_sub"], S.GREEN),
           "JF2C": (D["JF2C"]["h"], D["JF2C"]["mean_sub"], S.PURPLE)}
    fig = plt.figure(figsize=(7.2, 6.4))
    gs = fig.add_gridspec(4, 1, height_ratios=[1, 1, 1, 1.25], hspace=0.65)
    axa = [fig.add_subplot(gs[i, 0]) for i in range(3)]
    ax_b = fig.add_subplot(gs[3, 0])
    res = []
    for ax, (k, (h, sub, col)) in zip(axa, lev.items()):
        e = bp(env(h)[per]); x = bp(sub[per])
        j = pd.concat([x, e], axis=1).dropna()
        r = j.corr().iloc[0, 1]
        lr = [j.iloc[:, 0].corr(j.iloc[:, 1].shift(L)) for L in range(-7, 8)]
        il = int(np.nanargmax(np.abs(lr))); rl, Ll = lr[il], il - 7
        frac = float(x.var() / sub[per].dropna().sub(sub[per].mean()).var())
        neff_f = len(j) / 15.0 * 2          # ~2 independent samples per 15-day cycle
        p = 2 * stats.t.sf(abs(r) * np.sqrt((neff_f - 2) / (1 - r ** 2)), neff_f - 2)
        res.append((k, r, frac, p, col, rl, Ll))
        ax.fill_between(e.index, e / e.std(), color=S.BAND, lw=0, label="own spring–neap envelope")
        ax.plot(x.index, x / x.std(), color=col, lw=1.1, label=f"{k} flow, 9–22 d band")
        ax.axhline(0, color=S.GREY, lw=0.5); ax.set_ylim(-3.2, 3.2); ax.set_yticks([-2, 0, 2])
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y")); ax.tick_params(labelsize=7)
        ax.set_title(f"{k}: r = {r:.2f}, p = {p:.2f}", fontsize=8.5, loc="left")
        ax.legend(loc="upper right", ncol=2, fontsize=6.5, framealpha=0.9)
        if ax is not axa[-1]:
            ax.set_xticklabels([])
    axa[1].set_ylabel("Normalised (standard deviations)", fontsize=8)
    S.letter(axa[0], "a", dx=-0.05)
    xb = np.arange(len(res))
    ax_b.bar(xb - 0.18, [r[1] for r in res], 0.36, color=[r[4] for r in res], label="r with own envelope")
    ax_b.bar(xb + 0.18, [r[2] for r in res], 0.36, color=[r[4] for r in res], alpha=0.4, label="fortnightly share of subtidal variance")
    for i, r in enumerate(res):
        ax_b.text(i - 0.18, r[1] + (0.06 if r[1] >= 0 else -0.06), f"p = {r[3]:.2f}", ha="center", va="bottom" if r[1] >= 0 else "top", fontsize=6.5)
    ax_b.axhline(0, color=S.GREY, lw=0.6); ax_b.set_xticks(xb); ax_b.set_xticklabels([r[0] for r in res])
    ax_b.set_ylim(-0.8, 0.9); ax_b.legend(loc="upper left", ncol=2, fontsize=6.5); S.letter(ax_b, "b", dx=-0.05)
    ax_b.set_title("Correlation with the own envelope (dark) and fortnightly share of variance (light)", fontsize=8.5)
    S.save(fig, os.path.join(out, "fig_springneap_2026.png"))
    for k, r, frac, p, _, rl, Ll in res:
        kk = k.split()[0]
        M[f"sn_{kk}_rlag"] = round(rl, 2); M[f"sn_{kk}_lag"] = Ll
        M[f"sn_{kk}_r"] = round(r, 2); M[f"sn_{kk}_frac"] = round(frac * 100); M[f"sn_{kk}_p"] = round(p, 3)
    try:
        M.update(_years(out, D, surf))
    except Exception as e:
        import traceback; traceback.print_exc(); print("twolayer years:", e)
    return M


def _years(out, D, surf, min_days=150):
    """Deployment-year (Nov-Oct) mean subtidal along-channel flow at each level, with the median pressure of
    each deployment: is 2025-26 typical, and do deployment depths differ?"""
    def dyear(ix):
        return np.where(ix.month >= 11, ix.year, ix.year - 1)
    rows = {}
    for loc in LOCS:
        if loc not in D:
            continue
        ms = D[loc]["mean_sub"].dropna(); P = D[loc]["P_all"].dropna()
        g = ms.groupby(dyear(ms.index)).agg(["mean", "count"]); g["land"] = ms.lt(0).groupby(dyear(ms.index)).mean() * 100
        g["p"] = P.groupby(dyear(P.index)).median().reindex(g.index)
        rows[loc] = g[g["count"] >= min_days]
    sv = surf.dropna(); gs_ = sv.groupby(dyear(sv.index)).agg(["mean", "count"]); gs_["land"] = sv.lt(0).groupby(dyear(sv.index)).mean() * 100
    rows["surface"] = gs_[gs_["count"] >= min_days]
    cur = 2025
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.0), gridspec_kw=dict(wspace=0.45))
    cols = {"surface": S.BLUE, **LOCS}
    for ax, k in zip(axs, ["surface", "AS04", "JF2C"]):
        g = rows.get(k)
        if g is None or g.empty:
            ax.set_visible(False); continue
        ax.bar(g.index, g["mean"], color=[S.RED if y == cur else cols[k] for y in g.index], width=0.7)
        ax.axhline(0, color=S.GREY, lw=0.6)
        ax.set_title(k + ("" if k == "surface" else " near-bottom"), fontsize=8.5, loc="left")
        ax.set_xticks(list(g.index)); ax.set_xticklabels([f"{y % 100:02d}–{(y + 1) % 100:02d}" for y in g.index], rotation=90, fontsize=6.5)
        ax.tick_params(axis="y", labelsize=7)
        if k != "surface":
            lo, hi = ax.get_ylim(); pad = 0.06 * (hi - lo)
            for y, v, pz in zip(g.index, g["mean"], g["p"]):
                ax.text(y, v + (pad if v >= 0 else -pad), f"{pz:.0f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=5.5, color=S.GREY)
            ax.set_ylim(lo - 2 * pad, hi + 2 * pad)
    axs[0].set_ylabel("Mean subtidal flow (cm/s, + seaward)", fontsize=7.5)
    fig.suptitle("By deployment year (Nov–Oct); red: 2025–26; grey numbers: median instrument pressure (dbar)", fontsize=8, y=1.0)
    S.save(fig, os.path.join(out, "fig_twolayer_years.png"))
    a, j, s_ = rows["AS04"], rows["JF2C"], rows["surface"]
    pa, pj, ps = a[a.index < cur], j[j.index < cur], s_[s_.index < cur]
    def rg(g, c="mean", f="{:.1f}"):
        return f"{f.format(g[c].min())} to {f.format(g[c].max())}"
    def at(g, c, f="{:.1f}"):
        return f.format(g.loc[cur, c]) if cur in g.index else "—"
    return dict(yr_as04_n=len(pa), yr_as04_first=int(a.index.min()), yr_as04_rng=rg(pa), yr_as04_cur=at(a, "mean"),
                yr_as04_p=at(a, "p", "{:.0f}"), yr_as04_prng=rg(pa, "p", "{:.0f}"), yr_as04_nland=int((pa["mean"] < 0).sum()),
                yr_jf2c_n=len(pj), yr_jf2c_first=int(j.index.min()), yr_jf2c_rng=rg(pj), yr_jf2c_cur=at(j, "mean"),
                yr_jf2c_land=rg(pj, "land", "{:.0f}"), yr_jf2c_p=at(j, "p", "{:.0f}"), yr_jf2c_prng=rg(pj, "p", "{:.0f}"),
                yr_surf_n=len(ps), yr_surf_first=int(s_.index.min()), yr_surf_rng=rg(ps), yr_surf_cur=at(s_, "mean"))
