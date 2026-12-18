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
    fs = sorted(glob.glob(os.path.join(DATA, "sealevel", str(station), "*.csv.gz")))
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
