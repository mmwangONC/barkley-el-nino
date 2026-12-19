"""Shared loaders and methods for the Salish Sea observation pages.

Everything reads the harvested files on the `data` branch (see DATA_CATALOG.md there).
All times are UTC. Velocities in cm/s, positive along the stated channel axis.
"""
import os, glob, json
import numpy as np, pandas as pd

DATA = os.environ.get("SALISH_DATA", "data")
CACHE = os.environ.get("SALISH_CACHE", ".salish_cache")
os.makedirs(CACHE, exist_ok=True)

# ---------------------------------------------------------------- definitions
JDF_AXIS = 288.4          # deg T, seaward (principal axis of the JFCS box-mean flow)
SOG_AXIS = 305.0          # deg T, seaward along the Strait of Georgia
JDF_BOX = dict(lat=(48.18, 48.33), lon=(-124.05, -123.70))      # central Juan de Fuca box
SOG_BOX = dict(lat=(49.00, 49.22), lon=(-123.45, -123.20))      # Fraser-plume box
BASE_JDF = (2020, 2025)   # baseline years, Juan de Fuca radar
BASE_DEEP = (2008, 2025)  # baseline years, deep Strait of Georgia


def along(u, v, axis_deg):
    th = np.radians(axis_deg)
    return u * np.sin(th) + v * np.cos(th)


def godin(s):
    """Godin 24-24-25 h low-pass of an hourly series (gaps up to 6 h interpolated)."""
    s = s.asfreq("h")
    f = s.interpolate(limit=6, limit_area="inside")
    y = f.rolling(24, center=True).mean().rolling(24, center=True).mean().rolling(25, center=True).mean()
    return y


def daily(s, min_frac=0.75):
    """Daily mean, NaN where fewer than min_frac of the hours exist."""
    g = s.resample("D")
    m, n = g.mean(), g.count()
    return m.where(n >= 24 * min_frac)


def doy_clim(s, years, q=(0.1, 0.9), smooth=7):
    """Day-of-year mean and percentiles of a daily series over the given years."""
    b = s[(s.index.year >= years[0]) & (s.index.year <= years[1])]
    d = b.index.dayofyear.where(b.index.dayofyear < 366, 365)
    g = b.groupby(d)
    out = pd.DataFrame({"mean": g.mean(), "lo": g.quantile(q[0]), "hi": g.quantile(q[1]), "n": g.count()})
    if smooth:
        out[["mean", "lo", "hi"]] = out[["mean", "lo", "hi"]].rolling(smooth, center=True, min_periods=1).mean()
    return out


def on_year(clim, year):
    idx = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    d = np.minimum(idx.dayofyear, 365)
    return clim.reindex(d).set_index(idx)


# ---------------------------------------------------------------- HF radar
def radar_months(tag):
    return sorted(glob.glob(os.path.join(DATA, "radar", tag, "*.npz")))


def radar_box_hourly(tag, box=None, axis=None, mask_cov=None, min_cells=10, name=None):
    """Hourly box-mean (u, v) over cells inside `box`, or over cells whose record-long
    coverage exceeds `mask_cov`. Returns DataFrame(u, v, n, along)."""
    key = name or f"{tag}_{'cov%.2f' % mask_cov if mask_cov else 'box'}"
    cpath = os.path.join(CACHE, key + ".pkl")
    files = radar_months(tag)
    stamp = sum(os.path.getmtime(f) for f in files)
    if os.path.exists(cpath) and os.path.exists(cpath + ".stamp") and float(open(cpath + ".stamp").read()) == stamp:
        return pd.read_pickle(cpath)
    if mask_cov:
        # pass 1: coverage of each (lon,lat) cell over the whole record
        cnt, tot = {}, 0
        for f in files:
            z = np.load(f)
            ok = np.isfinite(z["u"]).sum(axis=0); tot += z["u"].shape[0]
            for lo, la, k in zip(np.round(z["lon"], 4), np.round(z["lat"], 4), ok):
                cnt[(lo, la)] = cnt.get((lo, la), 0) + k
        keep = {c for c, k in cnt.items() if k / tot > mask_cov}
    rows = []
    for f in files:
        z = np.load(f)
        lo, la = np.round(z["lon"], 4), np.round(z["lat"], 4)
        if mask_cov:
            sel = np.array([(a, b) in keep for a, b in zip(lo, la)])
        else:
            sel = (la >= box["lat"][0]) & (la <= box["lat"][1]) & (lo >= box["lon"][0]) & (lo <= box["lon"][1])
        U, V = z["u"][:, sel], z["v"][:, sel]
        n = np.isfinite(U).sum(axis=1)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            um, vm = np.nanmean(U, axis=1), np.nanmean(V, axis=1)
        t = pd.to_datetime(z["times"])
        rows.append(pd.DataFrame({"u": um, "v": vm, "n": n}, index=t))
    df = pd.concat(rows).sort_index()
    df = df[~df.index.duplicated()]
    df.loc[df["n"] < min_cells, ["u", "v"]] = np.nan
    df = df.resample("h").mean()
    if axis is not None:
        df["along"] = along(df["u"], df["v"], axis)
    df.to_pickle(cpath); open(cpath + ".stamp", "w").write(str(stamp))
    return df


def jdf_outflow_hourly(kind="box"):
    """kind='box': central-JdF box (V4 report Figs 7, 11-14, 18), >=10 cells.
       kind='A'  : cells with >50 % record coverage, >=20 cells (evidence figure, index A)."""
    if kind == "box":
        return radar_box_hourly("JFCS", box=JDF_BOX, axis=JDF_AXIS, min_cells=10, name="JFCS_box")
    return radar_box_hourly("JFCS", mask_cov=0.5, axis=JDF_AXIS, min_cells=20, name="JFCS_A")


def sog_outflow_hourly():
    return radar_box_hourly("SOGCS", box=SOG_BOX, axis=SOG_AXIS, min_cells=20, name="SOGCS_box")


def subtidal_daily(h):
    return daily(godin(h))


# ---------------------------------------------------------------- scalar series
def scalar(loc, cat, col=None):
    fs = sorted(glob.glob(os.path.join(DATA, "scalar", f"{loc}_{cat}", "*.csv.gz")))
    if not fs:
        return None
    X = pd.concat([pd.read_csv(f, index_col=0, parse_dates=True) for f in fs]).sort_index()
    X = X[~X.index.duplicated()]
    if col is None:
        return X
    c = [k for k in X.columns if k.startswith(col + "[")]
    return X[c[0]] if c else None


# ---------------------------------------------------------------- external series
def fraser():
    f = pd.read_csv(os.path.join(DATA, "fraser", "08MF005_daily.csv"), index_col=0, parse_dates=True)
    return f


def sealevel(station):
    # yearly files only: Friday Harbor also holds forecast.csv.gz (prediction only, no water level), which overlaps the
    # current year and, when read here, replaced about half of the 2026 observed hours with NaN (fixed 19 Dec 2026)
    fs = sorted(glob.glob(os.path.join(DATA, "sealevel", str(station), "[12][0-9][0-9][0-9].csv.gz")))
    if not fs:
        return None
    X = pd.concat([pd.read_csv(f, index_col=0, parse_dates=True) for f in fs]).sort_index()
    return X[~X.index.duplicated()].asfreq("h")


def nontidal_daily(station):
    """Daily mean of the Godin-filtered (observed - predicted) water level, cm."""
    X = sealevel(station)
    if X is None:
        return None
    return daily(godin((X["wl_m"] - X["pred_m"]) * 100))


def ndbc(station="46087"):
    fs = sorted(glob.glob(os.path.join(DATA, "ndbc", station, "*.csv.gz")))
    X = pd.concat([pd.read_csv(f, index_col=0, parse_dates=True) for f in fs]).sort_index()
    return X[~X.index.duplicated()]


def wind_stress(speed, dir_from, axis_deg, rho=1.225, cd=1.3e-3):
    """Wind stress (N/m2) projected on axis_deg (deg T, direction the stress points to)."""
    to = np.radians((dir_from + 180) % 360)
    ue, vn = speed * np.sin(to), speed * np.cos(to)
    W = np.hypot(ue, vn)
    return rho * cd * W * along(ue, vn, axis_deg)


def save_metrics(page, d):
    p = os.path.join(CACHE, "metrics.json")
    M = json.load(open(p)) if os.path.exists(p) else {}
    M.setdefault(page, {}).update(d)
    json.dump(M, open(p, "w"), indent=1, default=float)


# ---------------------------------------------------------------- coastline (GSHHS full resolution, clipped)
SITES = {"VJOR": (-124.0453, 48.4199, "Jordan River"), "VROC": (-123.5325, 48.2979, "Race Rocks"),
         "VATK": (-123.264433, 49.330067, "Point Atkinson"), "VSPT": (-123.2633, 49.20553, "Iona Spit"),
         "VCOL": (-123.17188, 49.01805, "Westshore Terminal"), "VGPT": (-123.291017, 48.873717, "Georgina Point")}


def draw_coast(ax, extent, land="#d9d9d9", edge="#7f7f7f"):
    """Fill land from the GSHHS full-resolution shoreline (Wessel & Smith), clipped to the Salish Sea."""
    from matplotlib.collections import PolyCollection
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "coast_salish.npz")
    z = np.load(p)
    x0, x1, y0, y1 = extent
    polys, cols, i = [], [], 0
    for t, n in zip(z["types"], z["lens"]):
        lo, la = z["lon"][i:i + n], z["lat"][i:i + n]; i += n
        if lo.max() < x0 or lo.min() > x1 or la.max() < y0 or la.min() > y1:
            continue
        polys.append(np.c_[lo, la]); cols.append(land if t % 2 == 1 else "white")
    ax.add_collection(PolyCollection(polys, facecolors=cols, edgecolors=edge, linewidths=0.4, zorder=3))
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    ax.set_aspect(1 / np.cos(np.radians((y0 + y1) / 2)))


def adcp_uv(loc, zmin=None, zmax=None):
    """Hourly u, v (cm/s) averaged over profiler bins. Nortek (AS04/JF2C): all 20 bins.
    RDI (SCVIP/SEVIP, upward-looking 150 kHz): bins with depth between zmin and zmax (m)."""
    import xarray as xr
    fs = sorted(glob.glob(os.path.join(DATA, "adcp", loc, "*.nc")))
    U, V = [], []
    for f in fs:
        with xr.open_dataset(f) as ds:
            t = pd.to_datetime(ds["time"].values)
            if "bin" in ds.dims:
                u, v = ds["u"].values, ds["v"].values
            elif "depth" in ds.dims:
                d = ds["depth"].values
                sel = np.ones(d.size, bool)
                if zmin is not None:
                    sel &= d >= zmin
                if zmax is not None:
                    sel &= d <= zmax
                u, v = ds["u"].values[sel], ds["v"].values[sel]
            else:
                continue
            u = np.where(np.abs(u) < 2, u, np.nan); v = np.where(np.abs(v) < 2, v, np.nan)
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                U.append(pd.Series(np.nanmean(u, axis=0) * 100, index=t)); V.append(pd.Series(np.nanmean(v, axis=0) * 100, index=t))
    if not U:
        return None
    u = pd.concat(U).sort_index(); v = pd.concat(V).sort_index()
    df = pd.DataFrame({"u": u[~u.index.duplicated()], "v": v[~v.index.duplicated()]})
    return df.resample("h").mean()


def sandheads_wind():
    fs = sorted(glob.glob(os.path.join(DATA, "wind_sandheads", "*.csv.gz")))
    X = pd.concat([pd.read_csv(f, index_col=0, parse_dates=True) for f in fs]).sort_index()
    X = X[~X.index.duplicated()]
    spd = X["wspd_kmh"] / 3.6
    dirf = X["wdir_10deg"] * 10.0
    dirf = dirf.where((X["wdir_10deg"] > 0) & (X["wdir_10deg"] <= 36))
    spd = spd.where(spd < 60)
    return pd.DataFrame({"WSPD": spd, "WDIR": dirf}).resample("h").mean()


_SITE_XY = {}


def site_xy(code, snap_km=1.5):
    """Plotting position of a radar site. GSHHS predates some port works (the Roberts Bank terminal
    expansion beside VCOL), so a site that falls in GSHHS water within `snap_km` of the shoreline is
    drawn on the nearest shoreline vertex. The true coordinates stay in SITES."""
    if code in _SITE_XY:
        return _SITE_XY[code]
    from matplotlib.path import Path
    x, y, _ = SITES[code]
    z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "coast_salish.npz"))
    i, best, inside = 0, (np.inf, x, y), False
    kx = 111.32 * np.cos(np.radians(y))
    for t, n in zip(z["types"], z["lens"]):
        lo, la = z["lon"][i:i + n], z["lat"][i:i + n]; i += n
        if abs(lo.mean() - x) > 1 or abs(la.mean() - y) > 1:
            continue
        if t % 2 == 1 and Path(np.c_[lo, la]).contains_point((x, y)):
            inside = True
        d = np.hypot((lo - x) * kx, (la - y) * 111.32); j = int(np.argmin(d))
        if d[j] < best[0]:
            best = (d[j], lo[j], la[j])
    _SITE_XY[code] = (x, y) if inside or best[0] > snap_km else (best[1], best[2])
    return _SITE_XY[code]


def neap_days():
    """Neap tides at Friday Harbor (Haro Strait): minima of the semidiurnal-band envelope of the NOAA tide prediction,
    from the yearly files plus the 13-month forecast (fetch step 'tideforecast'). Same envelope as fig_deep.fig_straining."""
    import glob
    from scipy import signal as sg
    base = os.path.join(DATA, "sealevel", "9449880")
    parts = [pd.read_csv(f, index_col=0, parse_dates=True)["pred_m"] for f in sorted(glob.glob(os.path.join(base, "2*.csv.gz")))]
    fp = os.path.join(base, "forecast.csv.gz")
    if os.path.exists(fp):
        parts.append(pd.read_csv(fp, index_col=0, parse_dates=True)["pred_m"])
    if not parts:
        return pd.DatetimeIndex([])
    P = pd.concat(parts).sort_index()
    P = P[~P.index.duplicated(keep="last")].interpolate(limit=6).dropna()
    sos = sg.butter(4, [1.7 / 24, 2.3 / 24], btype="band", fs=1.0, output="sos")
    sd = pd.Series(sg.sosfiltfilt(sos, P.values - P.mean()), index=P.index)
    env = np.sqrt((sd ** 2).rolling(25, center=True).mean()).resample("D").mean()
    mn = env.rolling(11, center=True).min()
    nd = env.index[(env == mn) & env.notna()]
    keep = [t for i, t in enumerate(nd) if i == 0 or (t - nd[i - 1]).days > 7]
    return pd.DatetimeIndex(keep)


def remote_wind_filled(axis_deg=340.0, fill_stations=("46041", "46029")):
    """Daily subtidal outer-coast wind stress (N/m2) along axis_deg at NDBC 46087, with days missing at 46087 filled
    from other NDBC outer-coast buoys in turn (46041 Cape Elizabeth WA, then 46029 Columbia River bar), each by a
    linear regression on the 46087 days that both have. Returns (series, source, fits): source is a daily Series
    naming the buoy each value came from ("46087" or the fill buoy); fits = {station: dict(slope, intercept, r, n)}."""
    def stress(st):
        W = ndbc(st)
        return daily(godin(wind_stress(W["WSPD"], W["WDIR"], axis_deg).resample("h").mean()))
    a = stress("46087")
    out, src, fits = a.copy(), pd.Series(np.where(a.notna(), "46087", ""), index=a.index), {}
    for st in fill_stations:
        try:
            b = stress(st)
        except Exception:
            continue
        both = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
        if len(both) < 365:
            continue
        sl, ic = np.polyfit(both["b"], both["a"], 1)
        fits[st] = dict(slope=float(sl), intercept=float(ic), r=float(both.corr().iloc[0, 1]), n=len(both))
        idx = out.index.union(b.index)
        out, src, bb = out.reindex(idx), src.reindex(idx).fillna(""), b.reindex(idx)
        fill = out.isna() & bb.notna()
        out[fill] = ic + sl * bb[fill]
        src[fill] = st
    return out, src, fits
