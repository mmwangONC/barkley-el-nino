"""Data catalogue for the 'Data for users' page.

One row per ONC site and instrument, built from the ONC deployment records harvested into
audit/deployments.csv and from the files actually delivered on the data branch. For each record:
first deployment, whether it is still deployed, depth, number of deployments, years of record,
share of deployed days that have data here, and the longest deployed stretch without data.
"""
import os, glob, html
import numpy as np, pandas as pd
import lib

SITE = {  # hand-written: what the place is and why a user might care
    "SCVIP": ("Strait of Georgia, Central node", "Deep-water renewal, hypoxia and warming of the deep Strait of Georgia; one of the longest cabled deep records on this coast."),
    "SEVIP": ("Strait of Georgia, East node", "Fraser-delta slope: renewal pulses arriving from Haro Strait, intermediate-depth oxygen."),
    "AS04": ("Juan de Fuca Strait, east (off Victoria)", "Estuarine exchange through the eastern strait; inflow of ocean water toward the Salish Sea."),
    "JF2C": ("Juan de Fuca Strait, central", "Deep inflow of shelf water into the Salish Sea, the source of renewal water."),
    "NCBC": ("Barkley Canyon, upper slope", "Upwelling, the California Undercurrent and El Niño heave on the continental slope."),
    "BACND": ("Barkley Canyon, node", "Oxygen-minimum-zone waters on the slope; canyon exchange."),
    "BACAX": ("Barkley Canyon, axis", "Near-bottom canyon water at about 1 km depth; slow deep-ocean change."),
    "FGPD": ("Folger Passage, deep", "Inner-shelf water off Barkley Sound; shelf response to upwelling and storms."),
    "FGPPN": ("Folger Pinnacle", "Near-surface shelf temperature; marine heatwaves on the outer coast."),
    "IONA": ("Iona (Fraser delta)", "Local wind over the southern Strait of Georgia."),
}
CAT = {"CTD": "CTD (temperature, salinity, pressure)", "OXYSENSOR": "Dissolved oxygen",
       "ADCP2MHZ": "Current profiler, 2 MHz", "ADCP150KHZ": "Current profiler, 150 kHz", "WINDMONITOR": "Wind"}


# first date harvested onto the data branch (fetch_onc_data.py ADCP / SCALAR); earlier deployed days are not counted as gaps
HARVEST_FROM = {("SCVIP", "ADCP150KHZ"): "2020-01-01", ("SEVIP", "ADCP150KHZ"): "2020-01-01", ("SEVIP", "CTD"): "2008-01-01",
                ("SEVIP", "OXYSENSOR"): "2008-01-01", ("SCVIP", "CTD"): "2008-01-01", ("SCVIP", "OXYSENSOR"): "2008-01-01",
                ("AS04", "CTD"): "2013-01-01", ("AS04", "OXYSENSOR"): "2013-01-01", ("JF2C", "CTD"): "2013-01-01",
                ("JF2C", "OXYSENSOR"): "2013-01-01", ("AS04", "ADCP2MHZ"): "2013-01-01", ("JF2C", "ADCP2MHZ"): "2013-01-01",
                ("IONA", "WINDMONITOR"): "2013-01-01", ("FGPPN", "CTD"): "2012-01-01"}


def _days_with_data(loc, cat):
    """Set of UTC days with any delivered value, from the scalar files (or ADCP monthly files)."""
    fs = glob.glob(os.path.join(lib.DATA, "adcp", loc, "*.nc"))
    X = None if (cat.startswith("ADCP") and fs) else lib.scalar(loc, cat)   # profiles, not the instrument's temperature log
    days = set()
    if X is not None and len(X):
        days = set(pd.DatetimeIndex(X.dropna(how="all").index).normalize())
    if cat.startswith("ADCP") and fs:
        for f in fs:  # a monthly file counts all its days (profiles are hourly when present)
            m = pd.Period(os.path.basename(f)[:7], "M")
            days |= set(pd.date_range(m.start_time, m.end_time.normalize(), freq="D"))
    return days


def _deployed_days(g, now):
    d = set()
    for b, e in zip(g["begin"], g["end"].fillna(now)):
        d |= set(pd.date_range(b.normalize(), e.normalize(), freq="D"))
    return d


def _longest_gap(missing):
    if not missing:
        return 0, None
    s = pd.DatetimeIndex(sorted(missing))
    run = (s.to_series().diff() != pd.Timedelta("1D")).cumsum()
    sizes = run.value_counts()
    k = sizes.idxmax()
    seg = s[run.values == k]
    return int(sizes.max()), (seg[0], seg[-1])


def build(figdir):
    p = os.path.join(lib.DATA, "audit", "deployments.csv")
    if not os.path.exists(p):
        return {}
    D = pd.read_csv(p)
    for c in ("begin", "end"):
        D[c] = pd.to_datetime(D[c], utc=True).dt.tz_convert(None)
    now = pd.Timestamp.utcnow().tz_localize(None).normalize()
    rows, years_total, nrec = [], 0.0, 0
    order = list(SITE)
    for (loc, cat), g in sorted(D.groupby(["locationCode", "deviceCategoryCode"]),
                                key=lambda kv: (order.index(kv[0][0]) if kv[0][0] in order else 99, kv[0][1])):
        hf = pd.Timestamp(HARVEST_FROM.get((loc, cat), "2009-01-01"))
        dep_all = _deployed_days(g, now)
        dep = {d for d in dep_all if d >= hf}
        have = _days_with_data(loc, cat) & dep
        miss = dep - have
        gap_n, gap = _longest_gap(miss)
        first = g["begin"].min()
        note = f"; days before {hf:%b %Y} not on this site's data branch" if first < hf else ""
        ongoing = g["end"].isna().any() or g["end"].max() >= now - pd.Timedelta("45D")
        yrs = len(have) / 365.25
        years_total += yrs; nrec += 1
        name, why = SITE.get(loc, (loc, ""))
        e = html.escape
        gap_txt = "none" if gap_n < 30 else f"{gap_n} d ({gap[0]:%b %Y}–{gap[1]:%b %Y})"
        status = "ongoing" if ongoing else f"ended {g['end'].max():%b %Y}"
        rows.append(
            f"<tr><td><b>{e(loc)}</b><br><span class='small'>{e(name)}</span></td><td>{e(CAT.get(cat, cat))}</td>"
            f"<td>{'mast' if cat == 'WINDMONITOR' else f'{g.depth.median():.0f} m'}</td><td>{first:%Y}–{'now' if ongoing else f'{g.end.max():%Y}'}<br><span class='small'>{status}, "
            f"{len(g)} deployments{note}</span></td><td>{yrs:.1f}</td><td>{100 * len(have) / max(len(dep), 1):.0f} %</td>"
            f"<td>{gap_txt}</td><td class='small'>{e(why)}</td></tr>")
    # radar
    for tag, nm, why in [("SOGCS", "HF radar, Strait of Georgia (25 MHz)", "Hourly surface currents over the Fraser plume and central strait."),
                         ("JFCS", "HF radar, Juan de Fuca Strait (16 MHz)", "Hourly surface outflow of the Salish Sea estuary."),
                         ("PRCS", "HF radar, Prince Rupert (25 MHz)", "Hourly surface currents in Chatham Sound and the Skeena plume.")]:
        fs = sorted(glob.glob(os.path.join(lib.DATA, "radar", tag, "*.npz")))
        if fs:
            m0, m1 = os.path.basename(fs[0])[:7], os.path.basename(fs[-1])[:7]
            span = (pd.Period(m1, "M") - pd.Period(m0, "M")).n + 1
            years_total += len(fs) / 12; nrec += 1
            rows.append(f"<tr><td><b>{tag}</b><br><span class='small'>{nm}</span></td><td>Surface current maps</td><td>surface (≈1 m)</td>"
                        f"<td>{m0[:4]}–now</td><td>{len(fs) / 12:.1f}</td><td>{100 * len(fs) / span:.0f} % of months</td><td>see coverage figure</td>"
                        f"<td class='small'>{why}</td></tr>")
    return {"catalog_rows": "".join(rows), "cat_nrec": nrec, "cat_years": f"{years_total:.0f}"}
