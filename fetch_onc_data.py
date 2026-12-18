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
import os, re, io, sys, json, time, gzip, argparse, datetime as dt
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
}
ADCP = {                        # loc: (device category, data product, first month to keep)
    "AS04":  ("ADCP2MHZ",   "NTS",     "2025-11"),
    "JF2C":  ("ADCP2MHZ",   "NTS",     "2025-11"),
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
    ("FGPPN", "CTD", 86400, 2012), ("FGPD", "CTD", 86400, 2009),
    ("NCBC",  "CTD", 86400, 2009), ("NCBC", "OXYSENSOR", 86400, 2009),
    ("BACND", "CTD", 86400, 2009), ("BACND", "OXYSENSOR", 86400, 2009),
    ("BACAX", "CTD", 86400, 2009), ("BACAX", "OXYSENSOR", 86400, 2009),
]
MAX_PENDING = 8                 # ONC data-product requests kept in flight at once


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


def merge_nc(paths, out):
    import xarray as xr
    dss = []
    for p in paths:
        try:
            dss.append(xr.open_dataset(p).load())
        except Exception as e:
            log(f"  unreadable {os.path.basename(p)}: {e}")
    if os.path.exists(out):
        dss.append(xr.open_dataset(out).load())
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
                log(f"adcp {loc} {m}: {e}")


# ================================================================== scalar time series
def scalar_fetch(loc, cat, a, b, rs):
    frames, params = [], dict(locationCode=loc, deviceCategoryCode=cat, dateFrom=iso(a), dateTo=iso(b),
                              resamplePeriod=rs, resampleType="avg", rowLimit=100000,
                              metadata="Minimum", qualityControl="clean")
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
    if not parts:
        return
    X = pd.concat(parts)
    if old is not None:
        X = pd.concat([old, X])
    X = X[~X.index.duplicated(keep="first")].sort_index()   # approved wins over provisional
    X.index.name = "date"; X.to_csv(path)
    M["fraser"] = {"last_day": str(X.index.max().date()), "n_days": int(len(X))}


# ================================================================== main
def main():
    global BUDGET_S
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--budget-min", type=float, default=300)
    ap.add_argument("--only", default="fraser,scalar,adcp,radar")
    a = ap.parse_args()
    if not TOK:
        sys.exit("ONC_TOKEN is not set")
    BUDGET_S = a.budget_min * 60
    os.makedirs(a.data, exist_ok=True)
    M = load_manifest(a.data)
    steps = dict(fraser=do_fraser, scalar=do_scalar, adcp=do_adcp, radar=do_radar)
    try:
        for k in [s.strip() for s in a.only.split(",") if s.strip()]:
            log(f"=== {k} ===")
            try:
                steps[k](a.data, M)
            except Exception as e:
                log(f"{k} stopped: {type(e).__name__}: {e}")
            save_manifest(a.data, M); M["runs"].pop()   # checkpoint
    finally:
        save_manifest(a.data, M)
        log(f"finished in {(time.time() - T0) / 60:.1f} min")


if __name__ == "__main__":
    main()
