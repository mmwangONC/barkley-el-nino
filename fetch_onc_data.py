#!/usr/bin/env python3
"""
fetch_onc_data.py - incremental data harvester for the ONC Salish Sea figure set.

Runs on GitHub Actions (token comes from the ONC_TOKEN repository secret, never
from a file). Writes compact files into DATA_DIR (default ./data), which the
workflow commits to the repository's `data` branch. Every run picks up where
the last one stopped, so the first runs backfill history and later runs only
add the newest data.

  radar/<TAG>/<YYYY-MM>.npz      hourly HF-radar totals (.tuv) on a coordinate-keyed grid
                                 keys: times (str, UTC yyyymmddTHHMMSS), lon, lat, u, v (cm/s, float32)
  adcp/<LOC>/<YYYY-MM>.nc        hourly-averaged ADCP profiles (NTS for ADCP2MHZ, RADCPTS for ADCP150KHZ)
  scalar/<LOC>_<CAT>/<YYYY>.csv.gz   hourly (VENUS) or daily (slope) CTD / oxygen, every sensor
  fraser/08MF005_daily.csv       Fraser River at Hope daily mean discharge: approved (GeoMet) + provisional (wateroffice)
  manifest.json                  progress, pending ONC data-product requests, and the last run's log

Usage:  ONC_TOKEN=... python fetch_onc_data.py --data data --budget-min 300 [--only radar,adcp,scalar,fraser]
Needs:  numpy pandas requests xarray netCDF4
"""
import os, re, glob, io, sys, json, time, gzip, argparse, datetime as dt
import concurrent.futures as cf
import numpy as np, pandas as pd, requests

B = "https://data.oceannetworks.ca/api"
TOK = os.environ.get("ONC_TOKEN", "")
S = requests.Session()
S.headers["User-Agent"] = "onc-salish-fetch (github actions)"
NOW = pd.Timestamp.now(tz="UTC").tz_localize(None).floor("h")
T0 = time.time()
BUDGET_S = 300 * 60
LOG = []

# ------------------------------------------------------------------ configuration
RADAR = {                       # tag: (device code, first month with totals)
    "JFCS":  ("STRAITOFJUANDEFUCAARRAY", "2020-03"),
    "SOGCS": ("STRAITOFGEORGIAARRAY",    "2012-08"),
    "PRCS":  ("PRINCERUPERTARRAY",       "2017-04"),
}
ALL_STEPS = "audit,fraser,sealevel,sealevel_monthly,tideforecast,ndbc,sandheads,indices,bakun,linep,cproof,scalar,refill,adcp,radar"
ADCP = {                        # loc: (device category, data product, first month to keep)
    "AS04":  ("ADCP2MHZ",   "NTS",     "2013-01"),   # earlier deployments too; months without one are skipped
    "JF2C":  ("ADCP2MHZ",   "NTS",     "2013-01"),
    "SCVIP": ("ADCP150KHZ", "RADCPTS", "2020-01"),
    "SEVIP": ("ADCP150KHZ", "RADCPTS", "2020-01"),
}
SCALAR = [                      # (loc, device category, resample seconds, first year)
    ("SCVIP", "CTD", 3600, 2008), ("SCVIP", "OXYSENSOR", 3600, 2008),
    ("SEVIP", "CTD", 3600, 2008), ("SEVIP", "OXYSENSOR", 3600, 2008),
    ("AS04",  "ADCP2MHZ", 86400, 2013), ("JF2C", "ADCP2MHZ", 86400, 2013),   # instrument temperature history
    # Juan de Fuca mooring CTD + O2 (AS04 2025-26 deployment ingested Dec 2026; JF2C pending ingestion).
    # Hourly; earlier deployments are picked up too if ONC holds them. Empty years are simply skipped.
    ("AS04",  "CTD", 3600, 2013), ("AS04", "OXYSENSOR", 3600, 2013),
    ("JF2C",  "CTD", 3600, 2013), ("JF2C", "OXYSENSOR", 3600, 2013),
    ("IONA",  "WINDMONITOR", 3600, 2013),
    ("FGPPN", "CTD", 86400, 2012), ("FGPD", "CTD", 86400, 2009),
    ("NCBC",  "CTD", 86400, 2009), ("NCBC", "OXYSENSOR", 86400, 2009),
    ("BACND", "CTD", 86400, 2009), ("BACND", "OXYSENSOR", 86400, 2009),
    ("BACAX", "CTD", 86400, 2009), ("BACAX", "OXYSENSOR", 86400, 2009),
]
MAX_PENDING = 16                # ONC data-product requests kept in flight at once


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True); LOG.append(line)


def left():
    return BUDGET_S - (time.time() - T0)


def months(first, last):
    return [p.strftime("%Y-%m") for p in pd.period_range(first, last, freq="M")]


def month_bounds(m):
    a = pd.Timestamp(m + "-01"); b = a + pd.offsets.MonthBegin(1)
    return a, b


def iso(t):
    return pd.Timestamp(t).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def get(path, retries=4, timeout=300, **params):
    """GET an ONC endpoint; never puts the token in log output."""
    params["token"] = TOK
    last = None
    for a in range(retries):
        try:
            r = S.get(f"{B}/{path}", params=params, timeout=timeout)
            if r.status_code in (429, 500, 502, 503, 504):
                last = f"HTTP {r.status_code}"; time.sleep(3 * (a + 1)); continue
            return r
        except requests.RequestException as e:
            last = type(e).__name__; time.sleep(3 * (a + 1))
    raise RuntimeError(f"{path} failed: {last}")


# ------------------------------------------------------------------ manifest
def load_manifest(d):
    p = os.path.join(d, "manifest.json")
    if os.path.exists(p):
        return json.load(open(p))
    return {"radar": {}, "adcp": {}, "scalar": {}, "fraser": {}, "runs": []}


def save_manifest(d, M):
    M["runs"] = (M.get("runs", []) + [{"finished_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                                       "minutes": round((time.time() - T0) / 60, 1),
                                       "log_tail": LOG[-60:]}])[-10:]
    json.dump(M, open(os.path.join(d, "manifest.json"), "w"), indent=1, default=str)


# ================================================================== HF radar
TSR = re.compile(r"_(\d{8}T\d{6})")


def parse_tuv(b):
    """CODAR .tuv totals: rows after %-headers; first four columns LOND LATD VELU VELV (cm/s)."""
    lon, lat, u, v = [], [], [], []
    for ln in b.decode("latin-1").split("\n"):
        if not ln or ln[0] == "%":
            continue
        p = ln.split()
        if len(p) < 4:
            continue
        try:
            a, c, e, f = float(p[0]), float(p[1]), float(p[2]), float(p[3])
        except ValueError:
            continue
        lon.append(a); lat.append(c); u.append(e); v.append(f)
    return np.array(lon), np.array(lat), np.array(u, np.float32), np.array(v, np.float32)


def list_tuv(dev, a, b):
    files, page = [], 1
    while True:
        r = get("archivefile/device", deviceCode=dev, fileExtension="tuv",
                dateFrom=iso(a), dateTo=iso(b), page=page)
        if r.status_code != 200:
            raise RuntimeError(f"list {dev} {a:%Y-%m}: HTTP {r.status_code}")
        j = r.json()
        for f in j.get("files", []):
            files.append(f["filename"] if isinstance(f, dict) else f)
        if not j.get("next"):
            break
        page += 1
    return sorted(set(files))


def dl_tuv(fn):
    for a in range(3):
        try:
            r = S.get(f"{B}/archivefile/download", params=dict(token=TOK, filename=fn), timeout=180)
            if r.status_code == 200:
                return fn, parse_tuv(r.content)
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 * (a + 1)); continue
            return fn, None
        except requests.RequestException:
            time.sleep(2 * (a + 1))
    return fn, None


def build_grid(recs, old=None):
    """recs: {timestamp: (lon,lat,u,v)}; old: dict from an existing npz to merge into."""
    if old is not None:
        for i, t in enumerate(old["times"]):
            t = str(t)
            if t in recs:
                continue
            m = np.isfinite(old["u"][i])
            recs[t] = (old["lon"][m], old["lat"][m], old["u"][i][m], old["v"][i][m])
    cells = np.unique(np.concatenate([np.stack([r[0], r[1]], 1).round(4) for r in recs.values()]), axis=0)
    idx = {tuple(c): k for k, c in enumerate(map(tuple, cells))}
    ts = sorted(recs)
    U = np.full((len(ts), len(cells)), np.nan, np.float32); V = U.copy()
    for i, t in enumerate(ts):
        lo, la, uu, vv = recs[t]
        for lo1, la1, u1, v1 in zip(np.round(lo, 4), np.round(la, 4), uu, vv):
            k = idx.get((lo1, la1))
            if k is not None:
                U[i, k] = u1; V[i, k] = v1
    return dict(times=np.array(ts), lon=cells[:, 0].astype(np.float32),
                lat=cells[:, 1].astype(np.float32), u=U, v=V)


def do_radar(D, M):
    cur = NOW.strftime("%Y-%m")
    for tag, (dev, first) in RADAR.items():
        st = M["radar"].setdefault(tag, {"complete": []})
        out = os.path.join(D, "radar", tag); os.makedirs(out, exist_ok=True)
        # newest first, so recent months are ready before the long backfill finishes
        for m in reversed(months(first, cur)):
            if m in st["complete"]:
                continue
            if left() < 15 * 60:
                log(f"radar {tag}: time budget reached, will continue next run"); return
            a, b = month_bounds(m); b = min(b, NOW + pd.Timedelta(hours=1))
            path = os.path.join(out, f"{m}.npz")
            old = dict(np.load(path)) if os.path.exists(path) else None
            have = set(map(str, old["times"])) if old is not None else set()
            try:
                files = list_tuv(dev, a, b)
            except Exception as e:
                log(f"radar {tag} {m}: {e}"); continue
            todo = [f for f in files if (mm := TSR.search(f)) and mm.group(1) not in have]
            recs, bad = {}, 0
            with cf.ThreadPoolExecutor(max_workers=16) as ex:
                for fn, res in ex.map(dl_tuv, todo):
                    mm = TSR.search(fn)
                    if res is None or not len(res[0]):
                        bad += 1; continue
                    recs[mm.group(1)] = res
            if recs or old is not None:
                if recs:
                    np.savez_compressed(path, **build_grid(recs, old))
                n = len(have) + len(recs)
            else:
                n = 0
            closed = month_bounds(m)[1] <= NOW - pd.Timedelta(days=3)   # allow late-arriving files
            tries = st.setdefault("tries", {}); tries[m] = tries.get(m, 0) + 1
            if closed and (bad == 0 or tries[m] >= 3):   # stop retrying files that never parse
                st["complete"].append(m); tries.pop(m, None)
            log(f"radar {tag} {m}: listed {len(files)}, new {len(recs)}, failed {bad}, total hours {n}"
                + (" (complete)" if m in st["complete"] else ""))


# ================================================================== ADCP data products
def dpd(method, **kw):
    return get("dataProductDelivery", method=method, timeout=180, **kw)


def adcp_request(loc, cat, prod, a, b):
    p = dict(locationCode=loc, deviceCategoryCode=cat, dataProductCode=prod, extension="nc",
             dateFrom=iso(a), dateTo=iso(b), dpo_qualityControl=1)
    if prod == "RADCPTS":
        p["dpo_ensemblePeriod"] = 3600
    else:   # Nortek time series: hourly averages
        p.update(dpo_resample="average", dpo_average=3600)
    r = dpd("request", **p)
    j = r.json()
    rid = j.get("dpRequestId")
    if not rid:
        raise RuntimeError(f"request refused: {str(j.get('errors') or j)[:200]}")
    rr = dpd("run", dpRequestId=rid).json()
    run = rr[0] if isinstance(rr, list) and rr else rr
    return dict(dpRequestId=rid, dpRunId=run.get("dpRunId"), submitted=NOW.isoformat(),
                est=j.get("estimatedFileSize"))


def adcp_download(run_id, tmpdir):
    """Download every netCDF of a finished run. Returns (paths, state): state in done/wait/lost."""
    paths, idx = [], 1
    while True:
        r = get("dataProductDelivery", method="download", dpRunId=run_id, index=idx, timeout=900)
        if r.status_code == 202:
            return paths, "wait"
        if r.status_code == 404:
            return paths, "done"
        if r.status_code != 200:
            return paths, "lost"     # e.g. 'file is missing' -> request again
        if r.content[:4] in (b"\x89HDF", b"CDF\x01", b"CDF\x02"):
            p = os.path.join(tmpdir, f"{run_id}_{idx:04d}.nc")
            open(p, "wb").write(r.content); paths.append(p)
        idx += 1


def to_bins(ds):
    """Nortek NTS files carry a 'depth' coordinate that is the instrument's (moving)
    depth plus bin offsets, so it differs from file to file and an outer join
    explodes it into hundreds of mostly-empty levels.  Put every file on a fixed
    bin index (1 = farthest from the transducer, shallowest for an upward-looking unit) and keep the depths as bin_depth(bin, time).
    Also repairs files merged the old way: each column's finite values are packed
    back into the first n cells, in their original order."""
    import xarray as xr
    if "depth" not in ds.dims or "nortek" not in str(ds.attrs.get("source", "")).lower():
        return ds
    n = int(ds.attrs.get("adcp_setup_number_cells", 0) or 0)
    if not n or ds.sizes["depth"] == n:
        if n and ds.sizes["depth"] == n:
            ds = ds.rename({"depth": "bin"}).assign_coords(bin=np.arange(1, n + 1))
            ds["bin_depth"] = (("bin",), np.asarray(ds.get("binmap_depth", ds["bin"]).values, float))
        return ds
    # old exploded file: pack along depth
    ref = "u" if "u" in ds else [v for v in ds.data_vars if ds[v].dims == ("depth", "time")][0]
    fin = np.isfinite(ds[ref].values)                     # (depth, time)
    order = np.argsort(~fin, axis=0, kind="stable")[:n]    # first n finite rows per column
    dz = np.broadcast_to(ds["depth"].values[:, None], fin.shape)
    out = {}
    for v in ds.data_vars:
        if ds[v].dims == ("depth", "time"):
            out[v] = (("bin", "time"), np.take_along_axis(ds[v].values, order, axis=0))
        elif "depth" not in ds[v].dims:
            out[v] = ds[v]
    out["bin_depth"] = (("bin", "time"), np.take_along_axis(dz, order, axis=0))
    return xr.Dataset(out, coords=dict(bin=np.arange(1, n + 1), time=ds["time"].values),
                      attrs=ds.attrs)


def merge_nc(paths, out):
    import xarray as xr
    dss = []
    for p in paths:
        try:
            dss.append(to_bins(xr.open_dataset(p).load()))
        except Exception as e:
            log(f"  unreadable {os.path.basename(p)}: {e}")
    if os.path.exists(out):
        dss.append(to_bins(xr.open_dataset(out).load()))
    if not dss:
        return 0
    ds = xr.concat(dss, dim="time", data_vars="minimal", coords="minimal", compat="override",
                   join="outer", combine_attrs="override").sortby("time")
    _, keep = np.unique(ds["time"].values, return_index=True)
    ds = ds.isel(time=np.sort(keep))
    enc = {v: {"zlib": True, "complevel": 4} for v in ds.data_vars if ds[v].dtype.kind in "fiu"}
    tmp = out + ".tmp"; ds.to_netcdf(tmp, encoding=enc); ds.close()
    for d_ in dss: d_.close()
    os.replace(tmp, out)
    return int(ds.sizes["time"])


def adcp_drain(D, M):
    """ONC prepares data products in minutes to hours.  After the other steps,
    keep collecting finished requests and submitting the next months until the
    time budget runs out, instead of waiting a week for the next run."""
    while left() > 15 * 60:
        pend = sum(len(v.get("pending", {})) for v in M["adcp"].values())
        if not pend:
            break
        log(f"adcp: {pend} requests pending at ONC, checking again in 3 min")
        time.sleep(180)
        do_adcp(D, M)
        save_manifest(D, M); M["runs"].pop()


def repair_adcp_files(D):
    """One-off: rewrite Nortek month files saved with the exploded depth axis."""
    import xarray as xr
    for f in sorted(glob.glob(os.path.join(D, "adcp", "*", "*.nc"))):
        try:
            with xr.open_dataset(f) as ds:
                bad = "depth" in ds.dims and "nortek" in str(ds.attrs.get("source", "")).lower()
            if bad:
                ds = to_bins(xr.open_dataset(f).load())
                enc = {v: {"zlib": True, "complevel": 4} for v in ds.data_vars if ds[v].dtype.kind in "fiu"}
                ds.to_netcdf(f + ".tmp", encoding=enc); os.replace(f + ".tmp", f)
                log(f"adcp repaired {os.path.relpath(f, D)}: {ds.sizes.get('bin')} bins x {ds.sizes['time']} times")
        except Exception as e:
            log(f"adcp repair {f}: {e}")


def do_adcp(D, M):
    tmp = os.path.join(os.environ.get("RUNNER_TEMP", "/tmp"), "adcp_dl"); os.makedirs(tmp, exist_ok=True)
    cur = NOW.strftime("%Y-%m")
    for loc, (cat, prod, first) in ADCP.items():
        st = M["adcp"].setdefault(loc, {"complete": [], "pending": {}})
        out = os.path.join(D, "adcp", loc); os.makedirs(out, exist_ok=True)
        # 1) collect finished requests
        for m, req in list(st["pending"].items()):
            if left() < 10 * 60:
                break
            try:
                if not req.get("dpRunId"):
                    rr = dpd("run", dpRequestId=req["dpRequestId"]).json()
                    run = rr[0] if isinstance(rr, list) and rr else rr
                    req["dpRunId"] = run.get("dpRunId")
                    if not req["dpRunId"]:
                        continue
                paths, state = adcp_download(req["dpRunId"], tmp)
                if state == "wait":
                    log(f"adcp {loc} {m}: still processing at ONC"); continue
                if state == "lost":
                    log(f"adcp {loc} {m}: files missing at ONC, will re-request"); st["pending"].pop(m); continue
                n = merge_nc(paths, os.path.join(out, f"{m}.nc")) if paths else 0
                st["pending"].pop(m)
                upto = req.get("dateTo")
                if month_bounds(m)[1] <= NOW - pd.Timedelta(days=3) and upto and pd.Timestamp(upto) >= month_bounds(m)[1]:
                    st["complete"].append(m)
                st.setdefault("last_to", {})[m] = upto
                log(f"adcp {loc} {m}: downloaded {len(paths)} files, {n} hourly records")
                for p in paths: os.remove(p)
            except Exception as e:
                log(f"adcp {loc} {m}: {e}")
        # 2) submit requests for missing or growing months (newest first)
        for m in reversed(months(first, cur)):
            if len(st["pending"]) >= MAX_PENDING or left() < 10 * 60:
                break
            nd = st.get("nodeploy", {}).get(m)
            if nd and (NOW - pd.Timestamp(nd)).days < 7:
                continue
            if m in st["complete"] or m in st["pending"]:
                continue
            a, b = month_bounds(m)
            prev = st.get("last_to", {}).get(m)
            if prev:
                a = max(a, pd.Timestamp(prev).tz_localize(None) if pd.Timestamp(prev).tzinfo else pd.Timestamp(prev))
            b = min(b, NOW)
            if b - a < pd.Timedelta(hours=6):
                continue
            try:
                req = adcp_request(loc, cat, prod, a, b); req["dateTo"] = b.isoformat()
                st["pending"][m] = req
                log(f"adcp {loc} {m}: requested {a:%Y-%m-%d %H:%M} to {b:%Y-%m-%d %H:%M} (est. {req.get('est')})")
            except Exception as e:
                if "'errorCode': 127" in str(e):           # no instrument deployed in that window
                    if b < NOW - pd.Timedelta(days=60):    # old month: nothing will appear later
                        st["complete"].append(m)
                    else:
                        st.setdefault("nodeploy", {})[m] = NOW.isoformat()
                    log(f"adcp {loc} {m}: no {cat} deployed in this month")
                else:
                    log(f"adcp {loc} {m}: {e}")


# ================================================================== scalar time series
def scalar_fetch(loc, cat, a, b, rs, qc="clean"):
    frames, params = [], dict(locationCode=loc, deviceCategoryCode=cat, dateFrom=iso(a), dateTo=iso(b),
                              resamplePeriod=rs, resampleType="avg", rowLimit=100000,
                              metadata="Minimum", qualityControl=qc)
    while True:
        r = get("scalardata/location", timeout=600, **params)
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:150]}")
        j = r.json()
        cols = {}
        for s in (j.get("sensorData") or []):
            dd = s.get("data") or {}
            if not dd.get("sampleTimes"):
                continue
            name = f"{s.get('sensorCategoryCode') or s.get('propertyCode')}[{s.get('unitOfMeasure', '')}]"
            cols[name] = pd.Series(dd["values"], index=pd.to_datetime(dd["sampleTimes"], format="mixed", utc=True))
        if cols:
            frames.append(pd.DataFrame(cols))
        nxt = j.get("next")
        if not nxt:
            break
        params = {k: v for k, v in (nxt.get("parameters") or {}).items() if k != "token"}
        if not params:
            break
    if not frames:
        return None
    X = pd.concat(frames).sort_index()
    X = X[~X.index.duplicated()]
    X.index = X.index.tz_convert(None)
    return X


def do_scalar(D, M):
    for loc, cat, rs, y0 in SCALAR:
        key = f"{loc}_{cat}"
        st = M["scalar"].setdefault(key, {"complete": []})
        out = os.path.join(D, "scalar", key); os.makedirs(out, exist_ok=True)
        for yr in range(NOW.year, y0 - 1, -1):
            if str(yr) in st["complete"]:
                continue
            if left() < 20 * 60:
                log("scalar: time budget reached"); return
            path = os.path.join(out, f"{yr}.csv.gz")
            old = pd.read_csv(path, index_col=0, parse_dates=True) if os.path.exists(path) else None
            a = pd.Timestamp(f"{yr}-01-01")
            if old is not None and len(old):
                a = max(a, old.index.max() - pd.Timedelta(days=2))
            b = min(pd.Timestamp(f"{yr + 1}-01-01"), NOW)
            try:
                X = scalar_fetch(loc, cat, a, b, rs)
                if X is None and yr >= NOW.year - 2:
                    # newly ingested deployments can be served as raw before ONC's QC flags are set
                    X = scalar_fetch(loc, cat, a, b, rs, qc="raw")
                    if X is not None:
                        st.setdefault("raw_years", [])
                        if str(yr) not in st["raw_years"]:
                            st["raw_years"].append(str(yr))
                        log(f"scalar {key} {yr}: clean empty, used raw ({len(X)} rows)")
            except Exception as e:
                log(f"scalar {key} {yr}: {e}"); continue
            if X is not None:
                if old is not None:
                    X = pd.concat([old[old.index < X.index.min()], X]).sort_index()
                X.to_csv(path, compression="gzip", float_format="%.5g")
            # a past year is final once it has data; recent empty years are retried
            # (ONC ingests recovered moorings months later, e.g. AS04/JF2C)
            if yr < NOW.year and (X is not None or yr < NOW.year - 2):
                st["complete"].append(str(yr))
            log(f"scalar {key} {yr}: {0 if X is None else len(X)} rows")


# ================================================================== gap refill and deployment audit
def do_refill(D, M, min_frac=0.5, every_days=30):
    refill_radar(D, M)
    _refill_scalar(D, M, min_frac, every_days)


def _refill_scalar(D, M, min_frac=0.5, every_days=30):
    """Re-request months that have little or no data inside years already marked complete,
    because ONC ingests recovered instruments and re-processes data months later.
    Each year is re-checked at most every `every_days` days."""
    R = M.setdefault("refill", {})
    for loc, cat, rs, y0 in SCALAR:
        key = f"{loc}_{cat}"
        folder = os.path.join(D, "scalar", key)
        for yr in range(y0, NOW.year + 1):
            path = os.path.join(folder, f"{yr}.csv.gz")
            tag = f"{key}/{yr}"
            last = R.get(tag)
            if last and (NOW - pd.Timestamp(last)).days < every_days:
                continue
            if left() < 25 * 60:
                log("refill: time budget reached"); return
            old = pd.read_csv(path, index_col=0, parse_dates=True) if os.path.exists(path) else None
            months = pd.date_range(f"{yr}-01-01", min(pd.Timestamp(f"{yr}-12-01"), NOW.normalize()), freq="MS")
            have = old.resample("MS").count().iloc[:, 0] if old is not None and len(old) else pd.Series(dtype=float)
            per_month = 86400 // rs * 30
            gaps = [m for m in months if have.get(m, 0) < min_frac * per_month]
            added = []
            for m in gaps:
                b = min(m + pd.offsets.MonthBegin(1), NOW)
                try:
                    X = scalar_fetch(loc, cat, m, b, rs)
                    qc = "clean"
                    if X is None:
                        X = scalar_fetch(loc, cat, m, b, rs, qc="raw"); qc = "raw"
                except Exception as e:
                    log(f"refill {key} {m:%Y-%m}: {e}"); continue
                if X is not None and len(X):
                    old = X if old is None else pd.concat([old, X]).sort_index()
                    old = old[~old.index.duplicated(keep="first")]
                    added.append(f"{m:%m}{'' if qc == 'clean' else 'r'}")
            if added:
                os.makedirs(folder, exist_ok=True)
                old.to_csv(path, compression="gzip", float_format="%.5g")
                log(f"refill {key} {yr}: filled months {','.join(added)} (r = raw QC)")
            R[tag] = NOW.isoformat()


def refill_radar(D, M, min_hours=550, every_days=30):
    """Give thin radar months (< min_hours hourly maps) another try, once a month."""
    R = M.setdefault("refill", {})
    for tag, st in M.get("radar", {}).items():
        for f in sorted(glob.glob(os.path.join(D, "radar", tag, "*.npz"))):
            m = os.path.basename(f)[:7]
            key = f"radar/{tag}/{m}"
            last = R.get(key)
            if last and (NOW - pd.Timestamp(last)).days < every_days:
                continue
            try:
                n = len(np.load(f)["times"])
            except Exception:
                n = 0
            if n < min_hours and m in st.get("complete", []):
                st["complete"].remove(m); st.get("tries", {}).pop(m, None)
                log(f"refill radar {tag} {m}: {n} h, queued for another try")
            R[key] = NOW.isoformat()


def do_audit(D, M):
    """Write ONC deployment records for every location/device category we harvest, so that a gap in
    the data can be told apart from a gap in deployment (audit/deployments.csv)."""
    pairs = sorted({(loc, cat) for loc, cat, _, _ in SCALAR} | {(loc, v[0]) for loc, v in ADCP.items()} | {("IONA", "WINDMONITOR")})
    rows = []
    for loc, cat in pairs:
        try:
            r = get("deployments", timeout=120, locationCode=loc, deviceCategoryCode=cat)
            for d in (r.json() if r.status_code == 200 else []) or []:
                rows.append(dict(locationCode=loc, deviceCategoryCode=cat, deviceCode=d.get("deviceCode"),
                                 begin=d.get("begin"), end=d.get("end"), depth=d.get("depth"), lat=d.get("lat"), lon=d.get("lon")))
        except Exception as e:
            log(f"audit {loc} {cat}: {e}")
    if rows:
        os.makedirs(os.path.join(D, "audit"), exist_ok=True)
        pd.DataFrame(rows).sort_values(["locationCode", "deviceCategoryCode", "begin"]).to_csv(os.path.join(D, "audit", "deployments.csv"), index=False)
        log(f"audit: {len(rows)} deployments written")


# ================================================================== Fraser River at Hope
def do_fraser(D, M):
    out = os.path.join(D, "fraser"); os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "08MF005_daily.csv")
    old = pd.read_csv(path, index_col=0, parse_dates=True) if os.path.exists(path) else None
    parts = []
    # (1) approved daily means (MSC GeoMet), whole record
    try:
        rows, off = [], 0
        while True:
            r = requests.get("https://api.weather.gc.ca/collections/hydrometric-daily-mean/items",
                             params=dict(STATION_NUMBER="08MF005", f="json", limit=10000, offset=off,
                                         sortby="DATE"), timeout=120)
            feats = r.json().get("features", [])
            rows += [(f["properties"]["DATE"], f["properties"]["DISCHARGE"]) for f in feats]
            if len(feats) < 10000:
                break
            off += 10000
        a = pd.DataFrame(rows, columns=["date", "Q"]).dropna()
        a["date"] = pd.to_datetime(a["date"]); a = a.set_index("date")["Q"]
        parts.append(a.rename("Q").to_frame().assign(status="approved"))
        log(f"fraser approved: {len(a)} days to {a.index.max():%Y-%m-%d}")
    except Exception as e:
        log(f"fraser approved: {e}")
    # (2) provisional real-time data, last ~18 months (wateroffice), averaged to daily
    try:
        a0 = (NOW - pd.Timedelta(days=540)).strftime("%Y-%m-%d %H:%M:%S")
        a1 = NOW.strftime("%Y-%m-%d %H:%M:%S")
        r = requests.get("https://wateroffice.ec.gc.ca/services/real_time_data/csv/inline",
                         params={"stations[]": "08MF005", "parameters[]": "47",
                                 "start_date": a0, "end_date": a1}, timeout=300)
        t = pd.read_csv(io.StringIO(r.text))
        dcol = [c for c in t.columns if "date" in c.lower()][0]
        vcol = [c for c in t.columns if "value" in c.lower()][0]
        t[dcol] = pd.to_datetime(t[dcol], utc=True).dt.tz_convert("Etc/GMT+8").dt.tz_localize(None)
        q = t.set_index(dcol)[vcol].astype(float)
        q = q.resample("D").mean().dropna()
        parts.append(q.rename("Q").to_frame().assign(status="provisional"))
        log(f"fraser provisional: {len(q)} days {q.index.min():%Y-%m-%d} to {q.index.max():%Y-%m-%d}")
    except Exception as e:
        log(f"fraser provisional: {e}")
    # (3) user-supplied WSC daily-mean files kept in the main branch (fills periods that
    #     fall outside both sources above, e.g. 2025), named fraser_08MF005_*_daily.csv
    import glob as _g
    for f in sorted(_g.glob("fraser_08MF005_*_daily.csv")):
        try:
            s = pd.read_csv(f, index_col=0, parse_dates=True)["Q"].astype(float)
            parts.append(s.rename("Q").to_frame().assign(status="provisional_supplied"))
            log(f"fraser supplement {f}: {len(s)} days")
        except Exception as e:
            log(f"fraser supplement {f}: {e}")
    if old is not None:
        parts.append(old)
    if not parts:
        return
    X = pd.concat(parts)
    rank = {"approved": 0, "provisional_supplied": 1, "provisional": 2}
    X["_r"] = X["status"].map(rank).fillna(3)
    X = X.sort_values("_r", kind="stable")
    X = X[~X.index.duplicated(keep="first")].drop(columns="_r").sort_index()  # approved > supplied > real-time
    X.index.name = "date"; X.to_csv(path)
    M["fraser"] = {"last_day": str(X.index.max().date()), "n_days": int(len(X))}


# ================================================================== external datasets
# Each is small, public and keyless; failures are logged and never stop the run.
COOPS = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"
TIDE_STATIONS = {   # id: (name, first year)
    "9443090": ("Neah Bay", 2008), "9444090": ("Port Angeles", 2008), "9449880": ("Friday Harbor", 2008),
    # coastal-trapped-wave chain, south to north
    "9410170": ("San Diego", 2014), "9410660": ("Los Angeles", 2014), "9412110": ("Port San Luis", 2014),
    "9414290": ("San Francisco", 2014), "9418767": ("Humboldt Bay", 2014), "9419750": ("Crescent City", 2014),
    "9431647": ("Port Orford", 2014), "9435380": ("South Beach", 2014), "9440910": ("Toke Point", 2014),
}


def _coops(st, product, beg, end):
    p = dict(station=st, product=product, begin_date=beg.strftime("%Y%m%d"), end_date=end.strftime("%Y%m%d"),
             datum="MSL", units="metric", time_zone="gmt", format="csv", application="ONC_research")
    if product == "predictions":
        p["interval"] = "h"
    r = requests.get(COOPS, params=p, timeout=180)
    if r.status_code != 200 or r.text.lstrip().lower().startswith("error") or "Error" in r.text[:200]:
        return None
    d = pd.read_csv(io.StringIO(r.text)); d.columns = [c.strip() for c in d.columns]
    if d.empty:
        return None
    t = pd.to_datetime(d["Date Time"]); v = d[[c for c in d.columns if c != "Date Time"][0]].astype(float)
    return pd.Series(v.values, index=t).sort_index()


def do_sealevel_monthly(D, M, stations=(9443090, 9444090, 9449880), y0=1980):
    """NOAA monthly mean sea level (MSL datum) since 1980, for long cross-strait comparisons."""
    out = os.path.join(D, "sealevel_monthly"); os.makedirs(out, exist_ok=True)
    for sid in stations:
        rows = []
        for a in range(y0, NOW.year + 1, 10):
            b = min(a + 9, NOW.year)
            try:
                r = requests.get(COOPS, timeout=120, params=dict(product="monthly_mean", station=sid, datum="MSL",
                                 units="metric", time_zone="gmt", format="json", application="ONC_salish",
                                 begin_date=f"{a}0101", end_date=f"{b}1231"))
                for x in r.json().get("data", []):
                    rows.append((f"{x['year']}-{int(x['month']):02d}-01", x.get("MSL")))
            except Exception as e:
                log(f"sealevel monthly {sid} {a}: {e}")
        if rows:
            df = pd.DataFrame(rows, columns=["month", "msl_m"]).drop_duplicates("month")
            df.to_csv(os.path.join(out, f"{sid}.csv"), index=False)
            log(f"sealevel monthly {sid}: {len(df)} months")


def do_tideforecast(D, M, sid="9449880"):
    """NOAA tide prediction at Friday Harbor (Haro Strait) from 1 Jan of this year to 13 months ahead: spring-neap watch windows."""
    out = os.path.join(D, "sealevel", sid); os.makedirs(out, exist_ok=True)
    a = pd.Timestamp(f"{NOW.year}-01-01"); end = (NOW + pd.DateOffset(months=13)).normalize()
    parts = []
    while a < end:
        b = min(a + pd.Timedelta(days=30), end)
        s = _coops(sid, "predictions", a, b)
        if s is not None:
            parts.append(s)
        a = b + pd.Timedelta(days=1)
    if parts:
        s = pd.concat(parts); s = s[~s.index.duplicated()]
        s.rename("pred_m").to_frame().to_csv(os.path.join(out, "forecast.csv.gz"))
        log(f"tide forecast {sid}: {s.index.min():%Y-%m-%d} to {s.index.max():%Y-%m-%d}")


def _on_the_hour(s):
    """Hourly values from 6-min preliminary water levels, matching the verified hourly_height
    product: the reading at HH:00, or, where it is missing, a linear interpolation between the
    readings on either side of HH:00 if both lie within 12 min of it; otherwise left empty.
    (A plain resample('h').mean() labels each hour by its start while its readings centre near
    HH:27, which shifts the tide by about half an hour and leaves a false semidiurnal oscillation
    of 15-35 cm in the non-tidal residual.)"""
    s = s.dropna()
    hours = pd.date_range(s.index.min().ceil("h"), s.index.max().floor("h"), freq="h")
    inst = s[s.index.minute == 0].reindex(hours)
    t = s.index.values
    i = np.searchsorted(t, hours.values)                       # first reading at or after HH:00
    ok = (i > 0) & (i < len(t))
    i = np.clip(i, 1, len(t) - 1)
    near = ok & ((hours.values - t[i - 1]) <= np.timedelta64(12, "m")) & ((t[i] - hours.values) <= np.timedelta64(12, "m"))
    interp = pd.Series(np.interp(hours.values.astype("int64"), t.astype("int64"), s.values), index=hours).where(near)
    return inst.fillna(interp)


def do_sealevel(D, M):
    st_all = M.setdefault("sealevel", {})
    for sid, (name, y0) in TIDE_STATIONS.items():
        st = st_all.setdefault(sid, {"complete": []})
        out = os.path.join(D, "sealevel", sid); os.makedirs(out, exist_ok=True)
        for yr in range(NOW.year, y0 - 1, -1):
            if str(yr) in st["complete"]:
                continue
            a = pd.Timestamp(f"{yr}-01-01"); b = min(pd.Timestamp(f"{yr}-12-31"), NOW)
            try:
                wl = _coops(sid, "hourly_height", a, b)          # verified, up to ~1 month ago
                pr = _coops(sid, "predictions", a, b)
                if yr >= NOW.year - 1:                            # preliminary 6-min for recent weeks
                    last = wl.index.max() if wl is not None else a
                    c = max(last, NOW - pd.Timedelta(days=60))
                    prelim = []
                    while c < b:
                        s = _coops(sid, "water_level", c, min(c + pd.Timedelta(days=30), b))
                        if s is not None: prelim.append(_on_the_hour(s))
                        c += pd.Timedelta(days=30)
                    if prelim:
                        p_ = pd.concat(prelim); p_ = p_[p_.index > (last if wl is not None else a - pd.Timedelta(hours=1))]
                        wl = p_ if wl is None else pd.concat([wl, p_])
                if wl is None and pr is None:
                    continue
                dd = lambda z: None if z is None else z[~z.index.duplicated(keep="first")]
                X = pd.DataFrame({"wl_m": dd(wl), "pred_m": dd(pr)})
                X = X[(X.index >= a) & (X.index < pd.Timestamp(f"{yr + 1}-01-01"))]
                X = X[~X.index.duplicated()].sort_index(); X.index.name = "time_utc"
                X.to_csv(os.path.join(out, f"{yr}.csv.gz"), compression="gzip", float_format="%.4f")
                if yr < NOW.year - 1:
                    st["complete"].append(str(yr))
                log(f"sealevel {name} {yr}: {X['wl_m'].notna().sum()} h, to {X['wl_m'].dropna().index.max()}")
            except Exception as e:
                log(f"sealevel {name} {yr}: {type(e).__name__}: {e}")


NDBC = "https://www.ndbc.noaa.gov/data"


def _ndbc_parse(txt):
    lines = [l for l in txt.splitlines() if l.strip() and not l.startswith("#")]
    if not lines:
        return None
    df = pd.read_csv(io.StringIO("\n".join(lines)), sep=r"\s+", header=None, na_values=["MM"])
    t = pd.to_datetime(dict(year=df[0], month=df[1], day=df[2], hour=df[3], minute=df[4]), errors="coerce")
    cols = ["WDIR", "WSPD", "GST", "WVHT", "DPD", "APD", "MWD", "PRES", "ATMP", "WTMP"]
    X = pd.DataFrame({c: pd.to_numeric(df[5 + i], errors="coerce").values for i, c in enumerate(cols)}, index=t.values)
    for c, bad in [("WDIR", 999), ("WSPD", 99), ("GST", 99), ("WVHT", 99), ("DPD", 99), ("APD", 99),
                   ("MWD", 999), ("PRES", 9999), ("ATMP", 999), ("WTMP", 999)]:
        X.loc[X[c] >= bad, c] = np.nan
    return X[X.index.notna()]


def do_ndbc(D, M, station="46087", y0=2008):
    import gzip, calendar
    st = M.setdefault("ndbc", {}).setdefault(station, {"complete": []})
    out = os.path.join(D, "ndbc", station); os.makedirs(out, exist_ok=True)
    for yr in range(y0, NOW.year + 1):
        if str(yr) in st["complete"]:
            continue
        urls = ([f"{NDBC}/historical/stdmet/{station}h{yr}.txt.gz"] if yr < NOW.year else []) + \
               ([f"{NDBC}/stdmet/{calendar.month_abbr[m]}/{station}{m if m < 10 else 'abc'[m - 10]}{yr}.txt.gz"
                 for m in range(1, 13)] + [f"{NDBC}/stdmet/{calendar.month_abbr[NOW.month - 1 or 12]}/{station}.txt",
                                           f"{NDBC}/realtime2/{station}.txt"] if yr >= NOW.year - 1 else [])
        parts = []
        for u in urls:
            try:
                r = requests.get(u, timeout=120)
                if r.status_code != 200:
                    continue
                txt = __import__("gzip").decompress(r.content).decode() if u.endswith(".gz") else r.text
                X = _ndbc_parse(txt)
                if X is not None:
                    parts.append(X[X.index.year == yr])
            except Exception as e:
                log(f"ndbc {station} {u.rsplit('/', 1)[-1]}: {e}")
        if not parts:
            if yr < NOW.year - 1: st["complete"].append(str(yr))
            continue
        X = pd.concat(parts).sort_index(); X = X[~X.index.duplicated(keep="first")]; X.index.name = "time_utc"
        X.to_csv(os.path.join(out, f"{yr}.csv.gz"), compression="gzip", float_format="%.2f")
        if yr < NOW.year - 1:
            st["complete"].append(str(yr))
        log(f"ndbc {station} {yr}: {len(X)} rows")


def do_ndbc_all(D, M):
    """46087 (Neah Bay entrance) and 46041 (Cape Elizabeth, WA outer coast), the second used to fill the 46087 gaps
    (no data 24 Nov 2020 - 22 Sep 2022, Aug-Sep 2025); 46029 (Columbia River bar) fills what 46041 also lacks (Mar-Sep 2022)."""
    for st in ("46087", "46041", "46029"):
        do_ndbc(D, M, st, y0=2008 if st == "46087" else 2015)


def do_sandheads(D, M, clim_id="1107010", y0=2008):
    """ECCC hourly weather at Sand Heads (MSC GeoMet climate-hourly)."""
    st = M.setdefault("sandheads", {"complete": []})
    out = os.path.join(D, "wind_sandheads"); os.makedirs(out, exist_ok=True)
    for yr in range(y0, NOW.year + 1):
        if str(yr) in st["complete"]:
            continue
        rows, failed = [], 0
        for mo in range(1, 13):                      # month by month: a whole-year query can time out
            a = pd.Timestamp(yr, mo, 1)
            if a > NOW:
                break
            b = a + pd.offsets.MonthBegin(1)
            for attempt in range(3):
                try:
                    r = requests.get("https://api.weather.gc.ca/collections/climate-hourly/items", timeout=180, params=dict(
                        CLIMATE_IDENTIFIER=clim_id, f="json", limit=2000,
                        datetime=f"{a:%Y-%m-%d}T00:00:00Z/{b:%Y-%m-%d}T00:00:00Z"))
                    for f in r.json().get("features", []):
                        p = f["properties"]
                        rows.append((p.get("UTC_DATE") or p.get("LOCAL_DATE"), p.get("WIND_DIRECTION"), p.get("WIND_SPEED"),
                                     p.get("TEMP"), p.get("STATION_PRESSURE")))
                    break
                except Exception as e:
                    if attempt == 2:
                        failed += 1; log(f"sandheads {yr}-{mo:02d}: {e}")
                    time.sleep(5)
        if not rows:
            if yr < NOW.year - 1: st["complete"].append(str(yr))
            continue
        X = pd.DataFrame(rows, columns=["time", "wdir_10deg", "wspd_kmh", "temp_c", "pres_kpa"])
        X["time"] = pd.to_datetime(X["time"], utc=True, errors="coerce").dt.tz_convert(None)
        X = X.dropna(subset=["time"]).set_index("time").sort_index(); X = X[~X.index.duplicated()]
        X.to_csv(os.path.join(out, f"{yr}.csv.gz"), compression="gzip")
        if yr < NOW.year and not failed:
            st["complete"].append(str(yr))
        log(f"sandheads {yr}: {len(X)} h" + (f" ({failed} months failed, will retry)" if failed else ""))


INDEX_URLS = {   # raw text files, saved as published
    "oni.ascii.txt": "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt",
    "RONI.ascii.txt": "https://www.cpc.ncep.noaa.gov/data/indices/RONI.ascii.txt",
    "ersst5.nino.mth.91-20.ascii": "https://www.cpc.ncep.noaa.gov/data/indices/ersst5.nino.mth.91-20.ascii",
    "pna.monthly.txt": "https://www.cpc.ncep.noaa.gov/products/precip/CWlink/pna/norm.pna.monthly.b5001.current.ascii.table",
    "pdo.ersst.v5.dat": "https://www.ncei.noaa.gov/pub/data/cmb/ersst/v5/index/ersst.v5.pdo.dat",
    "npgo.txt": ["https://www.o3d.org/npgo/data/NPGO.txt", "http://www.o3d.org/npgo/npgo.php"],
    "meiv2.data": "https://psl.noaa.gov/enso/mei/data/meiv2.data",
    "pdo.psl.csv": "https://psl.noaa.gov/pdo/data/pdo.timeseries.ersstv5.csv",
}


def do_indices(D, M):
    out = os.path.join(D, "indices"); os.makedirs(out, exist_ok=True)
    got = M.setdefault("indices", {})
    for name, us in INDEX_URLS.items():
        for u in ([us] if isinstance(us, str) else us):
            try:
                r = requests.get(u, timeout=120)
                if r.status_code == 200 and len(r.text) > 200 and "<html" not in r.text[:500].lower():
                    open(os.path.join(out, name), "w").write(r.text)
                    got[name] = NOW.isoformat(); log(f"index {name}: {len(r.text.splitlines())} lines"); break
                log(f"index {name}: HTTP {r.status_code} at {u}")
            except Exception as e:
                log(f"index {name}: {type(e).__name__} at {u}")


def _erddap_vars(base, ds):
    r = requests.get(f"{base}/info/{ds}/index.json", timeout=120); r.raise_for_status()
    rows = r.json()["table"]["rows"]
    return {x[1] for x in rows if x[0] == "variable"}, {x[1] for x in rows if x[0] == "dimension"}


def do_bakun(D, M, ds="erdUI486hr"):
    """PFEL upwelling index at 48N 125W, 6-hourly (coastwatch ERDDAP)."""
    base = "https://coastwatch.pfeg.noaa.gov/erddap"
    out = os.path.join(D, "bakun"); os.makedirs(out, exist_ok=True)
    try:
        vars_, dims = _erddap_vars(base, ds)
        v = [x for x in vars_ if "upwell" in x.lower()] or sorted(vars_ - dims)
        if dims:   # griddap
            d = sorted(dims)
            url = f"{base}/griddap/{ds}.csv?{v[0]}[(2008-01-01):1:(last)]" + "".join("[(0):1:(last)]" for _ in d if _ != "time")
        else:
            url = f"{base}/tabledap/{ds}.csv?time,{v[0]}&time>=2008-01-01"
        r = requests.get(url, timeout=300); r.raise_for_status()
        open(os.path.join(out, f"{ds}.csv"), "w").write(r.text)
        log(f"bakun {ds}: {len(r.text.splitlines()) - 2} rows")
    except Exception as e:
        log(f"bakun {ds}: {type(e).__name__}: {e}")


def do_linep(D, M):
    """IOS CTD casts at Line P station P4 (CIOOS Pacific ERDDAP)."""
    base = "https://data.cioospacific.ca/erddap"; ds = "IOS_CTD_Profiles"
    out = os.path.join(D, "linep"); os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "P4_IOS_CTD.csv.gz")
    last = M.get("linep_fetched")
    if os.path.exists(path) and last and NOW - pd.Timestamp(last) < pd.Timedelta(days=30):
        log("linep: fetched within 30 days, skipped"); return
    try:
        vars_, _ = _erddap_vars(base, ds)
        want = ["time", "latitude", "longitude", "depth", "PRESPR01", "sea_water_pressure", "sea_water_temperature",
                "sea_water_practical_salinity", "DOXYZZ01", "DOXMZZ01", "event_number", "filename"]
        cols = [c for c in want if c in vars_]
        url = (f"{base}/tabledap/{ds}.csv?{','.join(cols)}"
               "&latitude>=48.62&latitude<=48.70&longitude>=-126.72&longitude<=-126.62")
        r = requests.get(url, timeout=600); r.raise_for_status()
        with gzip.open(path, "wt") as fh:
            fh.write(r.text)
        M["linep_fetched"] = NOW.isoformat()
        log(f"linep P4: {len(r.text.splitlines()) - 2} rows, columns {cols}")
    except Exception as e:
        log(f"linep: {type(e).__name__}: {e}")


def do_cproof(D, M, lists=("LineP",), since=2023, max_mb=90):
    """C-PROOF glider gridded NetCDF (cproof.uvic.ca): new deployments since `since`.
    Takes the small real-time grid (<name>_grid.nc) where present, else the listed
    delayed/adjusted grid if it is under max_mb (GitHub's file limit is 100 MB)."""
    base = "https://cproof.uvic.ca/gliderdata/deployments"
    out = os.path.join(D, "cproof"); os.makedirs(out, exist_ok=True)
    st = M.setdefault("cproof", {"have": []})
    for lst in lists:
        try:
            r = requests.get(f"{base}/{lst}.txt", timeout=120); r.raise_for_status()
            urls = [l.strip() for l in r.text.splitlines() if l.strip().endswith(".nc")]
        except Exception as e:
            log(f"cproof {lst}: {e}"); continue
        for u in urls:
            u = u.replace("/./", "/")
            nm = u.split("/")[-3]
            m = re.search(r"-(20\d\d)\d{4}$", nm)
            if not m or int(m.group(1)) < since or nm in st["have"]:
                continue
            folder = u.rsplit("/", 1)[0]
            for cand in (f"{folder}/{nm}_grid.nc", u):
                try:
                    h = requests.head(cand, timeout=60, allow_redirects=True)
                    size = int(h.headers.get("Content-Length", 0)) / 1e6
                    if h.status_code != 200 or size == 0 or size > max_mb:
                        continue
                    fn = cand.rsplit("/", 1)[-1]
                    open(os.path.join(out, fn), "wb").write(requests.get(cand, timeout=900).content)
                    st["have"].append(nm); log(f"cproof {fn}: {size:.0f} MB"); break
                except Exception as e:
                    log(f"cproof {nm}: {type(e).__name__}: {e}")
            else:
                log(f"cproof {nm}: no file under {max_mb} MB")


# ================================================================== catalog
CATALOG = [
    ("radar/<TAG>/YYYY-MM.npz", "ONC HF radar hourly total vectors (.tuv): JFCS Juan de Fuca, SOGCS Strait of Georgia, PRCS Prince Rupert",
     "np.load: times (str yyyymmddTHHMMSS, UTC), lon, lat, u, v (cm/s, east/north). Grid differs month to month: key cells by rounded (lon,lat)."),
    ("adcp/<LOC>/YYYY-MM.nc", "ONC ADCP hourly averages: AS04, JF2C (Nortek 2 MHz, NTS), SCVIP, SEVIP (RDI 150 kHz, RADCPTS, 3600 s ensembles)",
     "xarray.open_dataset; u, v (m/s), depth bins, temperature, pressure as delivered by ONC"),
    ("scalar/<LOC>_<CAT>/YYYY.csv.gz", "ONC scalar sensors, all properties: CTD, OXYSENSOR at SCVIP, SEVIP, AS04, JF2C (hourly); FGPPN, FGPD, NCBC, BACND, BACAX (daily); Iona WINDMONITOR (hourly); ADCP2MHZ temperature (daily)",
     "pd.read_csv(index_col=0, parse_dates=True); columns 'sensor[unit]'; QC 'clean' (ONC flags applied), UTC"),
    ("fraser/08MF005_daily.csv", "Fraser River at Hope daily discharge 1912-present (status: approved / provisional_supplied / provisional)",
     "pd.read_csv(index_col=0, parse_dates=True); Q m3/s"),
    ("sealevel/<STATION>/YYYY.csv.gz", "NOAA CO-OPS hourly water level and tide prediction (MSL, m, UTC): Neah Bay, Port Angeles, Friday Harbor + coastal-trapped-wave chain San Diego to Toke Point",
     "wl_m (verified hourly_height, recent weeks preliminary), pred_m; surge = wl_m - pred_m"),
    ("sealevel/9449880/forecast.csv.gz", "NOAA CO-OPS hourly tide prediction at Friday Harbor (MSL datum, m), 1 Jan this year to 13 months ahead: spring-neap watch windows",
     "pd.read_csv(index_col=0, parse_dates=True); pred_m"),
    ("sealevel_monthly/<STATION>.csv", "NOAA CO-OPS monthly mean sea level since 1980 (MSL datum, m): Neah Bay, Port Angeles, Friday Harbor",
     "columns month, msl_m"),
    ("ndbc/46087/YYYY.csv.gz", "NDBC buoy 46087 Neah Bay: wind dir/speed/gust, waves, pressure, air/water temperature (UTC)", "pd.read_csv(index_col=0, parse_dates=True)"),
    ("ndbc/46041/YYYY.csv.gz", "NDBC buoy 46041 Cape Elizabeth (WA outer coast), from 2015: same columns; used to fill 46087 gaps", "pd.read_csv(index_col=0, parse_dates=True)"),
    ("ndbc/46029/YYYY.csv.gz", "NDBC buoy 46029 Columbia River bar, from 2015: same columns; second fill source for 46087 gaps", "pd.read_csv(index_col=0, parse_dates=True)"),
    ("wind_sandheads/YYYY.csv.gz", "ECCC Sand Heads (1107010) hourly wind: direction in tens of degrees (from), speed km/h; temp, pressure", "pd.read_csv(index_col=0, parse_dates=True)"),
    ("indices/*", "Climate indices as published: ONI, RONI, Nino regions (CPC), PNA, PDO (NCEI ERSSTv5), NPGO, MEI.v2", "raw text; see each provider's format"),
    ("bakun/erdUI486hr.csv", "PFEL Bakun upwelling index 48N 125W, 6-hourly", "ERDDAP csv (2nd line = units)"),
    ("linep/P4_IOS_CTD.csv.gz", "IOS CTD casts at Line P station P4 (48.65N 126.67W), 1972-present", "ERDDAP csv (2nd line = units); oxygen DOXYZZ01/DOXMZZ01 mL/L"),
    ("cproof/*.nc", "C-PROOF Line P glider gridded profiles, 2023-present deployments", "xarray.open_dataset; depth x time; T, S, oxygen_concentration (umol/L), potential_density"),
]


def write_catalog(D, M):
    L = ["# Data catalog", "", f"Last harvest: {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC by fetch_onc_data.py. "
         "ONC data © Ocean Networks Canada (CC-BY 4.0); other sources as credited.", "",
         "| Path | What | How to read | Files | Latest |", "|---|---|---|---|---|"]
    import glob as _g
    for pat, what, how in CATALOG:
        g = pat.replace("<TAG>", "*").replace("<LOC>", "*").replace("<CAT>", "*").replace("<STATION>", "*")
        g = re.sub(r"YYYY(-MM)?", "*", g)
        fs = sorted(_g.glob(os.path.join(D, g)))
        latest = os.path.basename(fs[-1]) if fs else "-"
        L.append(f"| `{pat}` | {what} | {how} | {len(fs)} | {latest} |")
    L += ["", "Progress, pending ONC data-product requests and the last run's log are in `manifest.json`."]
    open(os.path.join(D, "DATA_CATALOG.md"), "w").write("\n".join(L) + "\n")


# ================================================================== main
def main():
    global BUDGET_S
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--budget-min", type=float, default=300)
    ap.add_argument("--only", default=ALL_STEPS)
    a = ap.parse_args()
    if a.only.strip().lower() == "all":
        a.only = ALL_STEPS
    if not TOK and any(s in a.only for s in ("scalar", "adcp", "radar")):
        sys.exit("ONC_TOKEN is not set")
    BUDGET_S = a.budget_min * 60
    os.makedirs(a.data, exist_ok=True)
    M = load_manifest(a.data)
    steps = dict(audit=do_audit, refill=do_refill, fraser=do_fraser, sealevel=do_sealevel, sealevel_monthly=do_sealevel_monthly, tideforecast=do_tideforecast, ndbc=do_ndbc_all, sandheads=do_sandheads,
                 indices=do_indices, bakun=do_bakun, linep=do_linep, cproof=do_cproof,
                 scalar=do_scalar, adcp=do_adcp, radar=do_radar)
    todo = [s.strip() for s in a.only.split(",") if s.strip()]
    if "adcp" in todo:
        repair_adcp_files(a.data)
    try:
        for k in todo:
            log(f"=== {k} ===")
            try:
                steps[k](a.data, M)
            except Exception as e:
                log(f"{k} stopped: {type(e).__name__}: {e}")
            save_manifest(a.data, M); M["runs"].pop()   # checkpoint
        if "adcp" in todo:
            adcp_drain(a.data, M)
    finally:
        try:
            write_catalog(a.data, M)
        except Exception as e:
            log(f"catalog: {e}")
        save_manifest(a.data, M)
        log(f"finished in {(time.time() - T0) / 60:.1f} min")


if __name__ == "__main__":
    main()
