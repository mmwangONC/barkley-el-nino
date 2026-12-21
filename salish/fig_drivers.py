"""Page 2 - what drives the currents: EOF maps, rotary spectra and the variance budget,
recomputed from the harvested data (radar boxes, AS04/JF2C Nortek profilers, SCVIP RDI ADCP)."""
import os, glob, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy import signal
import lib, style as S

warnings.simplefilter("ignore", RuntimeWarning)
YEAR = 2026

# ------------------------------------------------------------------ EOF maps
EXT = {"JFCS": (-124.45, -123.30, 48.05, 48.62), "SOGCS": (-123.78, -122.95, 48.78, 49.45)}
SITES = {"JFCS": ["VJOR", "VROC"], "SOGCS": ["VATK", "VSPT", "VCOL", "VGPT"]}
AXIS = {"JFCS": lib.JDF_AXIS, "SOGCS": lib.SOG_AXIS}


def radar_cells(tag, year, cov=0.7):
    """Daily subtidal u, v at each grid cell with > cov hourly coverage in `year`."""
    fs = sorted(glob.glob(os.path.join(lib.DATA, "radar", tag, f"{year}-*.npz")))
    keys, U, V, T = {}, [], [], []
    for f in fs:
        z = np.load(f)
        for k in zip(np.round(z["lon"], 4), np.round(z["lat"], 4)):
            keys.setdefault(k, len(keys))
    n = len(keys)
    for f in fs:
        z = np.load(f)
        idx = np.array([keys[k] for k in zip(np.round(z["lon"], 4), np.round(z["lat"], 4))])
        u = np.full((len(z["times"]), n), np.nan); v = u.copy()
        u[:, idx] = z["u"]; v[:, idx] = z["v"]
        U.append(u); V.append(v); T.append(pd.to_datetime(z["times"]))
    t = pd.DatetimeIndex(np.concatenate(T))
    U = pd.DataFrame(np.vstack(U), index=t).sort_index(); V = pd.DataFrame(np.vstack(V), index=t).sort_index()
    U = U[~U.index.duplicated()].resample("h").mean(); V = V[~V.index.duplicated()].resample("h").mean()
    keep = (U.notna().mean() > cov).values
    U, V = U.loc[:, keep], V.loc[:, keep]
    lon = np.array([k[0] for k in keys])[keep]; lat = np.array([k[1] for k in keys])[keep]
    def sub(X):
        X = X.interpolate(limit=6, limit_area="inside")
        return X.rolling(24, center=True).mean().rolling(24, center=True).mean().rolling(25, center=True).mean().resample("D").mean()
    return sub(U), sub(V), lon, lat


def eof(U, V):
    X = np.hstack([U.values, V.values])
    good = np.isfinite(X).mean(axis=1) > 0.8
    X = X[good]
    X = X - np.nanmean(X, axis=0)
    X = np.where(np.isfinite(X), X, 0.0)
    u_, s, vt = np.linalg.svd(X, full_matrices=False)
    frac = s ** 2 / np.sum(s ** 2)
    n = U.shape[1]
    return frac, vt[:, :n], vt[:, n:], u_ * s, U.index[good]


def fig_eof(out, year=2024):
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.6), gridspec_kw=dict(hspace=0.18, wspace=0.08, height_ratios=[0.62, 1]))
    M = {}
    for r, tag in enumerate(["JFCS", "SOGCS"]):
        U, V, lon, lat = radar_cells(tag, year)
        frac, eu, ev, pc, t = eof(U, V)
        th = np.radians(AXIS[tag])
        for k in range(2):
            a, b = eu[k].copy(), ev[k].copy()
            if k == 0 and np.mean(a * np.sin(th) + b * np.cos(th)) < 0:
                a, b = -a, -b
            amp = np.hypot(a, b); amp = amp / amp.max()
            ax = axs[r, k]
            lib.draw_coast(ax, EXT[tag])
            q = ax.quiver(lon, lat, a / np.hypot(a, b), b / np.hypot(a, b), amp, cmap="viridis", clim=(0, 1),
                          scale=34 if tag == "SOGCS" else 40, width=0.0028, headwidth=3.5, headlength=4, zorder=2)
            label_sites(ax, SITES[tag])
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{'Juan de Fuca' if tag == 'JFCS' else 'Strait of Georgia'} EOF{k + 1}\n{frac[k] * 100:.0f} % of variance", fontsize=9)
            M[f"eof_{tag}_{k + 1}"] = round(frac[k] * 100)
        M[f"eof_{tag}_cells"] = int(U.shape[1]); M[f"eof_{tag}_days"] = int(len(t))
    fig.subplots_adjust(bottom=0.14)
    cax = fig.add_axes([0.25, 0.075, 0.5, 0.015])
    cb = fig.colorbar(q, cax=cax, orientation="horizontal"); cb.set_label("Relative amplitude of the mode (arrows show direction only)")
    S.save(fig, os.path.join(out, "fig_eof.png"))
    M["eof_year"] = year
    return M


# ------------------------------------------------------------------ rotary spectra
def series_uv():
    """Hourly (u, v) for each site and layer in the latest common period."""
    jb = lib.jdf_outflow_hourly("box"); sb = lib.sog_outflow_hourly()
    out = {"JdF surface (radar box)": jb[["u", "v"]], "SoG surface (radar plume box)": sb[["u", "v"]]}
    for loc, lab in [("AS04", "JdF ~98 m (AS04)"), ("JF2C", "JdF ~174 m (JF2C)")]:
        d = lib.adcp_uv(loc)
        if d is not None:
            out[lab] = d
    for z0, z1, lab in [(10, 40, "SoG Central 10–40 m (SCVIP ADCP)"), (100, 200, "SoG Central 100–200 m (SCVIP ADCP)"),
                        (250, 275, "SoG Central 250–275 m (SCVIP ADCP)")]:
        d = lib.adcp_uv("SCVIP", z0, z1)
        if d is not None:
            out[lab] = d
    return out


def rotary(df, seg_days=30):
    w = (df["u"] + 1j * df["v"]).interpolate(limit=6, limit_area="inside")
    w = w.dropna()
    w = w - w.mean()
    f, P = signal.welch(w.values, fs=24.0, window="hann", nperseg=seg_days * 24, return_onesided=False, detrend=False)
    o = np.argsort(f)
    return f[o], P[o], len(w)


def fig_spectra(out, S_uv, t0):
    groups = [("Juan de Fuca", ["JdF surface (radar box)", "JdF ~98 m (AS04)", "JdF ~174 m (JF2C)"]),
              ("Strait of Georgia", ["SoG surface (radar plume box)", "SoG Central 10–40 m (SCVIP ADCP)",
                                     "SoG Central 100–200 m (SCVIP ADCP)", "SoG Central 250–275 m (SCVIP ADCP)"])]
    cols = [S.BLUE, S.GREEN, S.PURPLE, S.ORANGE]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6), sharex=True, gridspec_kw=dict(hspace=0.3, wspace=0.28))
    M = {}
    for r, (name, labs) in enumerate(groups):
        for c, (side, sign) in enumerate([("clockwise", -1), ("counter-clockwise", 1)]):
            ax = axs[r, c]
            for lab, col in zip([l for l in labs if l in S_uv], cols):
                f, P, n = rotary(S_uv[lab][t0:])
                m = (np.sign(f) == sign) & (np.abs(f) > 0)
                ax.loglog(np.abs(f[m]), P[m], color=col, lw=1, label=lab)
                M[f"nh_{lab.split()[0]}_{lab.split()[1]}"] = n
            for fr, txt in [(0.93, "O1"), (1.0027, "K1"), (1.932, "M2"), (2.0, "S2")]:
                ax.axvline(fr, color=S.GREY, lw=0.5, ls=":")
            if sign < 0:
                ax.axvline(1.514, color=S.RED, lw=0.8, ls="--")
                ax.text(1.55, ax.get_ylim()[0] * 3 if ax.get_ylim()[0] > 0 else 1, "f", color=S.RED, fontsize=7)
            ax.axvspan(1 / 60, 0.8, color="#f3efe4", lw=0, zorder=0)
            ax.set_title(f"{name}: {side}")
            if c == 0:
                ax.set_ylabel("Rotary PSD ((cm/s)² per cpd)")
            if r == 1:
                ax.set_xlabel("Frequency (cycles per day)")
            ax.set_xlim(1 / 40, 12)
        axs[r, 1].legend(loc="lower left", fontsize=6.3)
    S.save(fig, os.path.join(out, "fig_spectra.png"))
    return M


# ------------------------------------------------------------------ variance budget
CONST = {"M2": 12.4206012, "S2": 12.0, "N2": 12.65834751, "K2": 11.96723606, "K1": 23.93447213, "O1": 25.81933871,
         "P1": 24.06588766, "Q1": 26.868350, "M4": 6.210300601, "MS4": 6.103339275, "Mf": 327.8599387, "Mm": 661.3111655}


def tidefit(a):
    t = (a.index - a.index[0]) / pd.Timedelta(hours=1)
    ok = a.notna().values
    cols = [np.ones(len(t))]
    for P in CONST.values():
        w = 2 * np.pi / P * t.values
        cols += [np.cos(w), np.sin(w)]
    X = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(X[ok], a.values[ok], rcond=None)
    return pd.Series(X @ beta - beta[0], index=a.index)


def drivers(axis_local, local="sandheads"):
    W = lib.ndbc("46087")
    rem = lib.daily(lib.godin(lib.wind_stress(W["WSPD"], W["WDIR"], 340.0).resample("h").mean()))
    if local == "sandheads":
        L = lib.sandheads_wind()
    else:
        L = W[["WSPD", "WDIR"]].resample("h").mean()
    loc = lib.daily(lib.godin(lib.wind_stress(L["WSPD"], L["WDIR"], axis_local)))
    fr = lib.fraser()["Q"].astype(float)
    return {"local wind": loc, "remote wind (46087)": rem, "Fraser": fr}


def budget(a, D, maxlag=10):
    a = a.dropna(how="all")
    tide = tidefit(a)
    tot = a.var()
    res = a - tide
    sub_h = lib.godin(res)
    subfrac = sub_h.var() / tot
    sub = lib.daily(sub_h)
    env = lib.daily(np.sqrt((tide ** 2).rolling(25, center=True).mean()))
    D = dict(D, **{"spring–neap": env})
    X = {}
    for k, s in D.items():
        best = (0, 0.0)
        for L in range(0, maxlag + 1):
            r = sub.corr(s.shift(L))
            if np.isfinite(r) and abs(r) > abs(best[1]):
                best = (L, r)
        X[k] = s.shift(best[0]).rename(k)
    df = pd.concat([sub.rename("y")] + list(X.values()), axis=1).dropna()
    def r2(cols):
        Z = np.column_stack([np.ones(len(df))] + [(df[c] - df[c].mean()) / df[c].std() for c in cols])
        b, *_ = np.linalg.lstsq(Z, df["y"].values, rcond=None)
        e = df["y"].values - Z @ b
        return 1 - e.var() / df["y"].var()
    names = list(X)
    R2 = r2(names)
    part = {k: max(R2 - r2([c for c in names if c != k]), 0) for k in names}
    sp = sum(part.values())
    share = {"tide": tide.var() / tot}
    for k in names:
        share[k] = subfrac * R2 * part[k] / sp if sp > 0 else 0
    # what the drivers cannot explain is split into (i) sub-daily, non-tidal variance (inertial, sea breeze, fronts, eddies, noise),
    # which the Godin low-pass removes before the regression, and (ii) the daily (subtidal) variance the regression leaves unexplained
    share["daily, unexplained"] = subfrac * (1 - R2)
    share["sub-daily, non-tidal"] = max(1 - sum(share.values()), 0.0)
    share["unexplained"] = share["daily, unexplained"] + share["sub-daily, non-tidal"]
    return share, dict(R2=R2, subfrac=subfrac, n=len(df), period=f"{a.dropna().index.min():%b %Y}–{a.dropna().index.max():%b %Y}")


def fig_budget(out, S_uv, t_moor):
    rows = []
    jd = drivers(lib.JDF_AXIS, "46087"); sd = drivers(lib.SOG_AXIS, "sandheads")
    spec = [("JdF surface (radar box)", lib.JDF_AXIS, jd, ("2020-03-01", "2025-12-31")),
            ("JdF ~98 m (AS04)", lib.JDF_AXIS, jd, (t_moor, None)), ("JdF ~174 m (JF2C)", lib.JDF_AXIS, jd, (t_moor, None)),
            ("SoG surface (radar plume box)", lib.SOG_AXIS, sd, ("2020-01-01", "2025-12-31")),
            ("SoG Central 10–40 m (SCVIP ADCP)", 300.0, sd, (None, None)),
            ("SoG Central 100–200 m (SCVIP ADCP)", 300.0, sd, (None, None)),
            ("SoG Central 250–275 m (SCVIP ADCP)", 300.0, sd, (None, None))]
    M = {}
    for lab, ax_, D, (a0, a1) in spec:
        if lab not in S_uv:
            continue
        d = S_uv[lab][a0:a1]
        a = lib.along(d["u"], d["v"], ax_)
        sh, info = budget(a, D)
        rows.append((lab, sh, info))
        key = {"JdF surface (radar box)": "jdf_surf", "JdF ~98 m (AS04)": "as04", "JdF ~174 m (JF2C)": "jf2c",
               "SoG surface (radar plume box)": "sog_surf", "SoG Central 10–40 m (SCVIP ADCP)": "scvip_top",
               "SoG Central 100–200 m (SCVIP ADCP)": "scvip_mid", "SoG Central 250–275 m (SCVIP ADCP)": "scvip_bot"}[lab]
        for k, v in sh.items():
            if k in ("daily, unexplained", "sub-daily, non-tidal"):
                continue
            M[f"bud_{key}_{k.split()[0].replace('–', '_')}"] = round(v * 100)
        M[f"bud_{key}_subun"] = round(sh["daily, unexplained"] * 100); M[f"bud_{key}_hf"] = round(sh["sub-daily, non-tidal"] * 100)
        M[f"bud_{key}_sub"] = round(info["subfrac"] * 100)
        loc_part = sh.get("local wind", 0) / info["subfrac"] if info["subfrac"] > 0 else 0
        M[f"bud_{key}_local_sub"] = round(loc_part * 100)
        M[f"bud_{key}_R2"] = round(info["R2"], 2); M[f"bud_{key}_R2pct"] = round(info["R2"] * 100); M[f"bud_{key}_period"] = info["period"]
    order = ["tide", "local wind", "remote wind (46087)", "Fraser", "spring–neap", "daily, unexplained", "sub-daily, non-tidal"]
    colors = [S.BLUE, S.ORANGE, S.PURPLE, S.GREEN, "#d4b106", "#a6a6a6", "#e3e3e3"]
    fig, ax = plt.subplots(figsize=(7.2, 0.5 * len(rows) + 1.4))
    for i, (lab, sh, info) in enumerate(rows):
        left = 0
        for k, c in zip(order, colors):
            v = max(sh.get(k, 0), 0)
            ax.barh(i, v, left=left, color=c, edgecolor="white", lw=0.5, label=k if i == 0 else None)
            if v > 0.06:
                ax.text(left + v / 2, i, f"{v * 100:.0f}", ha="center", va="center", fontsize=6.5, color="k" if k in ("daily, unexplained", "sub-daily, non-tidal") else "white")
            left += v
        ax.text(1.01, i, info["period"], va="center", fontsize=6.3, color=S.GREY)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); ax.invert_yaxis()
    ax.set_xlim(0, 1); ax.set_xlabel("Fraction of along-channel current variance")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.45, -0.22 if len(rows) > 4 else -0.35), fontsize=6.5)
    ax.set_title("What explains the hourly current variance at each site and level (100 % = all variance, tides included)", fontsize=8.5)
    S.save(fig, os.path.join(out, "fig_budget.png"))
    return M


def build(out):
    M = {}
    try:
        M.update(fig_eof(out))
    except Exception as e:
        print(f"drivers fig_eof: {type(e).__name__}: {e}")
    try:
        M.update(fig_driver_maps(out))
    except Exception as e:
        import traceback; traceback.print_exc()
        print(f"drivers fig_driver_maps: {type(e).__name__}: {e}")
    try:
        M.update(fig_som(out))
    except Exception as e:
        print(f"drivers fig_som: {type(e).__name__}: {e}")
    try:
        S_uv = series_uv()
        moor = [S_uv[k].dropna().index.min() for k in S_uv if "AS04" in k or "JF2C" in k]
        t0 = max(moor + [pd.Timestamp("2025-11-01")]) if moor else pd.Timestamp(f"{YEAR}-01-01")
        M["spec_start"] = t0.strftime("%d %b %Y")
        M.update(fig_spectra(out, S_uv, t0))
        M.update(fig_budget(out, S_uv, t0))
    except Exception as e:
        import traceback; traceback.print_exc()
        print(f"drivers spectra/budget: {type(e).__name__}: {e}")
    return M


# ------------------------------------------------------------------ self-organizing map of SoG surface states
SOM_SITES = ["VATK", "VSPT", "VCOL", "VGPT"]


def radar_daily(tag, years, cov_year, cov=0.7):
    """Daily subtidal u, v for `years` on the cells with > cov hourly coverage in `cov_year`."""
    fs = sorted(f for y in years for f in glob.glob(os.path.join(lib.DATA, "radar", tag, f"{y}-*.npz")))
    keys = {}
    for f in fs:
        z = np.load(f)
        for k in zip(np.round(z["lon"], 4), np.round(z["lat"], 4)):
            keys.setdefault(k, len(keys))
    n = len(keys); U, V, T = [], [], []
    for f in fs:
        z = np.load(f)
        idx = np.array([keys[k] for k in zip(np.round(z["lon"], 4), np.round(z["lat"], 4))])
        u = np.full((len(z["times"]), n), np.nan, dtype=np.float32); v = u.copy()
        u[:, idx] = z["u"]; v[:, idx] = z["v"]
        U.append(u); V.append(v); T.append(pd.to_datetime(z["times"]))
    t = pd.DatetimeIndex(np.concatenate(T))
    U = pd.DataFrame(np.vstack(U), index=t).sort_index(); V = pd.DataFrame(np.vstack(V), index=t).sort_index()
    U = U[~U.index.duplicated()].resample("h").mean(); V = V[~V.index.duplicated()].resample("h").mean()
    keep = (U.loc[str(cov_year)].notna().mean() > cov).values
    U, V = U.loc[:, keep], V.loc[:, keep]
    lon = np.array([k[0] for k in keys])[keep]; lat = np.array([k[1] for k in keys])[keep]
    def sub(X):
        X = X.interpolate(limit=6, limit_area="inside")
        return X.rolling(24, center=True).mean().rolling(24, center=True).mean().rolling(25, center=True).mean().resample("D").mean()
    return sub(U), sub(V), lon, lat


def train_som(X, rows=2, cols=3, iters=60, seed=0):
    """Batch SOM on complete daily fields X (days x 2n), linear initialisation on the first two PCs."""
    g = np.array([(r, c) for r in range(rows) for c in range(cols)], float)
    mu = X.mean(0); u_, s, vt = np.linalg.svd(X - mu, full_matrices=False)
    sc = s[:2] / np.sqrt(len(X))
    W = mu + ((g[:, 0:1] - (rows - 1) / 2) / max(rows - 1, 1) * 2 * sc[1] * vt[1]
              + (g[:, 1:2] - (cols - 1) / 2) / max(cols - 1, 1) * 2 * sc[0] * vt[0])
    d2g = ((g[:, None, :] - g[None, :, :]) ** 2).sum(-1)
    for i in range(iters):
        sig = 1.5 * (0.4 / 1.5) ** (i / (iters - 1))
        bmu = np.argmin(((X[:, None, :] - W[None]) ** 2).sum(-1), axis=1)
        h = np.exp(-d2g[bmu] / (2 * sig ** 2))                    # days x nodes
        W = (h.T @ X) / h.sum(0)[:, None]
    return W


def som_classify(W, U, V, min_frac=0.8):
    """Best-matching node for each day, using the cells observed that day (needs >= min_frac of them)."""
    X = np.hstack([U.values, V.values]); ok = np.isfinite(X)
    good = ok.mean(1) >= min_frac
    out = pd.Series(np.nan, index=U.index)
    for i in np.where(good)[0]:
        m = ok[i]
        out.iloc[i] = np.argmin(((X[i, m] - W[:, m]) ** 2).mean(1))
    return out


def fig_som(out, year=2024, recent=None):
    recent = recent or pd.Timestamp.now().year
    U, V, lon, lat = radar_daily("SOGCS", sorted({year, recent}), year)
    Uy, Vy = U.loc[str(year)], V.loc[str(year)]
    X = np.hstack([Uy.values, Vy.values]); good = np.isfinite(X).mean(1) >= 0.85
    Xg = X[good]; Xg = np.where(np.isfinite(Xg), Xg, np.nanmean(Xg, axis=0))   # few gaps: fill with the cell mean
    W = train_som(Xg)
    n = U.shape[1]
    spd = np.hypot(W[:, :n], W[:, n:]).mean(1)
    order = np.argsort(spd)                                     # state 1 = weakest
    W, spd = W[order], spd[order]
    cls_y = som_classify(W, Uy, Vy)
    cls_r = som_classify(W, U.loc[str(recent)], V.loc[str(recent)])
    freq = cls_y.value_counts(normalize=True).reindex(range(6), fill_value=0)

    fig, axs = plt.subplots(2, 3, figsize=(7.2, 6.6), gridspec_kw=dict(hspace=0.22, wspace=0.05))
    ext = EXT["SOGCS"]
    # draw every second grid cell in each direction so that the arrows can be read
    # (radar cells are 1 km apart): keep one cell per 2 km x 2 km square
    bx = np.floor((lon - lon.min()) * 111.32 * np.cos(np.radians(lat.mean())) / 2.0).astype(int)
    by = np.floor((lat - lat.min()) * 111.32 / 2.0).astype(int)
    _, first = np.unique(bx * 10000 + by, return_index=True)
    thin = np.ones(len(lon), bool)   # every 1 km cell (set to the 2 km lattice above to thin)
    for k, ax in enumerate(axs.flat):
        a, b = W[k, :n], W[k, n:]; s = np.hypot(a, b)
        lib.draw_coast(ax, ext)
        q = ax.quiver(lon[thin], lat[thin], (a / s)[thin], (b / s)[thin], s[thin], cmap="viridis", clim=(0, 30),
                      scale=34, width=0.0028, headwidth=3.5, headlength=4, zorder=2)
        for st in SOM_SITES:
            x, y = lib.site_xy(st)
            ax.plot(x, y, "^", color=S.RED, mec="k", mew=0.5, ms=5.5, zorder=5)
            ax.annotate(st, (x, y), xytext=(3, 2), textcoords="offset points", fontsize=7, color="k", zorder=6,
                        bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"State {k + 1}: {freq[k] * 100:.0f} % of days\nmean speed {spd[k]:.1f} cm/s", fontsize=8)
    fig.subplots_adjust(bottom=0.13)
    cax = fig.add_axes([0.25, 0.07, 0.5, 0.015])
    cb = fig.colorbar(q, cax=cax, orientation="horizontal"); cb.set_label("Current speed (cm/s); arrows show direction")
    S.save(fig, os.path.join(out, "fig_som.png"))

    # 2026 sequence and state mix compared with the training year
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 4.6), gridspec_kw=dict(hspace=0.45, height_ratios=[1, 1]))
    c = cls_r.dropna() + 1
    a1.scatter(c.index, c.values, s=6, c=c.values, cmap="viridis", vmin=1, vmax=6)
    a1.set_yticks(range(1, 7)); a1.set_ylabel("State (1 weak … 6 strong)")
    a1.set_title(f"Daily surface state, {recent} (classified on the {year} map)")
    import matplotlib.dates as mdates
    a1.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    my = (cls_y + 1).groupby(cls_y.index.month).mean(); mr = (cls_r + 1).groupby(cls_r.index.month).mean()
    nr = cls_r.groupby(cls_r.index.month).count()
    mr = mr.where(nr >= 10).reindex(range(1, 13))
    a2.plot(my.index, my.values, "o-", color=S.GREY, label=f"{year} (training year)")
    a2.plot(mr.index, mr.values, "o-", color=S.BLUE, label=f"{recent}")
    a2.set_xticks(range(1, 13)); a2.set_xticklabels(list("JFMAMJJASOND")); a2.set_ylim(1, 6)
    a2.set_ylabel("Mean state rank"); a2.set_title("Monthly mean state rank (months with ≥ 10 classified days)")
    a2.legend(loc="upper left", ncol=2)
    S.save(fig, os.path.join(out, "fig_som_recent.png"))

    son = lambda s: (s[s.index.month.isin([9, 10, 11])] + 1).mean()
    sspd = lambda s: float(np.nanmean(spd[s[s.index.month.isin([9, 10, 11])].dropna().astype(int).values]))
    last = cls_r.dropna().index.max()
    return dict(som_year=year, som_recent=recent, som_cells=int(n), som_days=int(good.sum()),
                som_spd_min=round(float(spd[0]), 1), som_spd_max=round(float(spd[-1]), 1),
                som_son_train=round(float(son(cls_y)), 2), som_son_recent=round(float(son(cls_r)), 2),
                som_son_spd_train=round(sspd(cls_y), 1), som_son_spd_recent=round(sspd(cls_r), 1),
                som_son_n_train=int(cls_y[cls_y.index.month.isin([9, 10, 11])].notna().sum()),
                som_son_n_recent=int(cls_r[cls_r.index.month.isin([9, 10, 11])].notna().sum()),
                som_freq=", ".join(f"{f * 100:.0f}" for f in freq),
                som_recent_days=int(cls_r.notna().sum()), som_recent_last=f"{last:%d %b %Y}" if pd.notna(last) else "n/a")


# ------------------------------------------------------------------ per-cell driver maps
def label_sites(ax, codes, fs=7):
    for st in codes:
        x, y = lib.site_xy(st)
        ax.plot(x, y, "^", color=S.RED, mec="k", mew=0.5, ms=5.5, zorder=5)
        ax.annotate(st, (x, y), xytext=(3, 2), textcoords="offset points", fontsize=fs, color="k", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))


def cell_budget(tag, year, maxlag=10, cov=0.8):
    U, V, lon, lat = radar_daily(tag, [year], year, cov=cov)
    axis = AXIS[tag]; th = np.radians(axis)
    Y = U * np.sin(th) + V * np.cos(th)                                  # daily subtidal along-channel, cm/s
    D = drivers(axis, "46087" if tag == "JFCS" else "sandheads")
    box = lib.jdf_outflow_hourly("box") if tag == "JFCS" else lib.sog_outflow_hourly()
    a = lib.along(box["u"], box["v"], axis)[str(year)].dropna()
    D["spring–neap"] = lib.daily(np.sqrt((tidefit(a) ** 2).rolling(25, center=True).mean()))
    names = list(D)
    Y = Y.loc[str(year)]
    Ym = Y.values; n = Ym.shape[1]
    lagged, best = {}, {}
    for k, s in D.items():
        rs = []
        for L in range(maxlag + 1):
            x = s.shift(L).reindex(Y.index).values
            ok = np.isfinite(x)[:, None] & np.isfinite(Ym)
            xm = np.where(ok, x[:, None], np.nan); ym = np.where(ok, Ym, np.nan)
            xa = xm - np.nanmean(xm, 0); ya = ym - np.nanmean(ym, 0)
            rs.append(np.nansum(xa * ya, 0) / np.sqrt(np.nansum(xa ** 2, 0) * np.nansum(ya ** 2, 0)))
        rs = np.array(rs)
        best[k] = np.nanargmax(np.abs(np.nan_to_num(rs)), axis=0)
        lagged[k] = np.column_stack([s.shift(L).reindex(Y.index).values for L in range(maxlag + 1)])
    R2 = np.full(n, np.nan); part = np.full((n, len(names)), np.nan)
    for j in range(n):
        X = np.column_stack([lagged[k][:, best[k][j]] for k in names]); y = Ym[:, j]
        ok = np.isfinite(X).all(1) & np.isfinite(y)
        if ok.sum() < 60:
            continue
        X, y = X[ok], y[ok]; X = (X - X.mean(0)) / X.std(0)
        def r2(cols):
            Z = np.column_stack([np.ones(len(y))] + [X[:, c] for c in cols])
            b, *_ = np.linalg.lstsq(Z, y, rcond=None)
            return 1 - (y - Z @ b).var() / y.var()
        R2[j] = r2(range(len(names)))
        for i in range(len(names)):
            part[j, i] = max(R2[j] - r2([c for c in range(len(names)) if c != i]), 0)
    return lon, lat, names, R2, part, best["local wind"]


def fig_driver_maps(out, year=2024):
    from matplotlib.colors import ListedColormap, BoundaryNorm
    ext = (-124.45, -122.85, 48.12, 49.42)
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.9), gridspec_kw=dict(wspace=0.05))
    dcol = {"local wind": S.ORANGE, "remote wind (46087)": S.PURPLE, "Fraser": S.GREEN, "spring–neap": "#d4b106"}
    for ax in axs:
        lib.draw_coast(ax, ext); ax.set_xticks([]); ax.set_yticks([])
    M = {}
    for tag in ("JFCS", "SOGCS"):
        lon, lat, names, R2, part, lag = cell_budget(tag, year)
        ok = np.isfinite(R2)
        dom = np.argmax(np.nan_to_num(part), 1); mx = np.nanmax(np.nan_to_num(part), 1)
        col = np.array([dcol[names[d]] if m >= 0.05 else "#bbbbbb" for d, m in zip(dom, mx)])
        kw = dict(s=3.2, marker="s", linewidths=0, zorder=2)
        axs[0].scatter(lon[ok], lat[ok], c=col[ok], **kw)
        sc1 = axs[1].scatter(lon[ok], lat[ok], c=R2[ok], cmap="viridis", vmin=0, vmax=0.6, **kw)
        sc2 = axs[2].scatter(lon[ok], lat[ok], c=lag[ok], cmap=ListedColormap(plt.get_cmap("plasma")(np.linspace(0, 0.9, 11))),
                             norm=BoundaryNorm(np.arange(-0.5, 11), 11), **kw)
        lw = names.index("local wind"); rw = names.index("remote wind (46087)")
        M[f"dm_{tag}_cells"] = int(ok.sum())
        M[f"dm_{tag}_R2med"] = round(float(np.nanmedian(R2)), 2)
        M[f"dm_{tag}_local_pct"] = round(float(np.mean((dom[ok] == lw) & (mx[ok] >= 0.05)) * 100))
        M[f"dm_{tag}_remote_pct"] = round(float(np.mean((dom[ok] == rw) & (mx[ok] >= 0.05)) * 100))
        M[f"dm_{tag}_lagmed"] = int(np.median(lag[ok]))
    for ax in axs:
        label_sites(ax, ["VJOR", "VROC", "VATK", "VSPT", "VCOL", "VGPT"], fs=6.5)
    axs[0].set_title(f"(a) Dominant subtidal driver, {year}", fontsize=9)
    axs[1].set_title("(b) Variance explained (R²)", fontsize=9)
    axs[2].set_title("(c) Best lag of the local wind (days)", fontsize=9)
    from matplotlib.patches import Patch
    axs[0].legend(handles=[Patch(color=c, label=k) for k, c in dcol.items()] + [Patch(color="#bbbbbb", label="none above 5 %")],
                  loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=6.5, frameon=False)
    fig.subplots_adjust(bottom=0.2)
    for ax, sc, lab, tk in [(axs[1], sc1, "R² of daily subtidal along-channel current", None), (axs[2], sc2, "Lag (days)", range(0, 11, 2))]:
        p = ax.get_position()
        cax = fig.add_axes([p.x0 + 0.1 * p.width, p.y0 - 0.06, 0.8 * p.width, 0.025])
        fig.colorbar(sc, cax=cax, orientation="horizontal", label=lab, ticks=tk)
    S.save(fig, os.path.join(out, "fig_driver_maps.png"))
    M["dm_year"] = year
    return M
