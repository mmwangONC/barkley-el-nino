"""Data page - map of what is observed and a live coverage timeline."""
import os, glob, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import lib, style as S

warnings.simplefilter("ignore", RuntimeWarning)

ONC = {"SCVIP": (-123.4257, 49.0398, "SoG Central 300 m"), "SEVIP": (-123.3170, 49.0426, "SoG East 170 m"),
       "AS04": (-123.3911, 48.3007, "AS04 113 m"), "JF2C": (-124.2154, 48.3567, "JF2C 182 m"),
       "FGPD": (-125.2805, 48.8138, "Folger 25/96 m"), "NCBC": (-126.1746, 48.4274, "Barkley Upper Slope 396 m"),
       "BACAX": (-126.0502, 48.3168, "Barkley Canyon 985 m")}
EXT = {"46087": (-124.727, 48.493, "NDBC 46087"), "NEAH": (-124.612, 48.368, "Neah Bay"), "PANG": (-123.440, 48.125, "Port Angeles"),
       "FHAR": (-123.013, 48.546, "Friday Harbor"), "SANDH": (-123.303, 49.106, "Sand Heads"), "P4": (-126.667, 48.650, "Line P, P4"),
       "BAKUN": (-125.0, 48.0, "Bakun 48°N 125°W")}


def footprint(tag, year, cov=0.3):
    fs = sorted(glob.glob(os.path.join(lib.DATA, "radar", tag, f"{year}-*.npz")))
    cnt, tot = {}, 0
    for f in fs:
        z = np.load(f); ok = np.isfinite(z["u"]).sum(axis=0); tot += z["u"].shape[0]
        for lo, la, k in zip(np.round(z["lon"], 4), np.round(z["lat"], 4), ok):
            cnt[(lo, la)] = cnt.get((lo, la), 0) + k
    pts = np.array([k for k, v in cnt.items() if v / max(tot, 1) > cov])
    return pts


def fig_map(out, year=2025):
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    lib.draw_coast(ax, (-127.0, -122.4, 47.75, 49.75))
    for tag, col, lab in [("JFCS", S.BLUE, "HF radar JFCS (16 MHz)"), ("SOGCS", S.GREEN, "HF radar SOGCS (25 MHz)")]:
        p = footprint(tag, year)
        if len(p):
            ax.plot(p[:, 0], p[:, 1], "s", color=col, ms=1.3, alpha=0.6, label=lab, zorder=2)
    off = {"SCVIP": (-34, -3), "SEVIP": (4, -11), "JF2C": (-10, -12), "AS04": (5, 3)}
    for k, (x, y, nm) in ONC.items():
        ax.plot(x, y, "o", color=S.RED, mec="k", mew=0.5, ms=6, zorder=6)
        ax.annotate(k, (x, y), xytext=off.get(k, (4, 3)), textcoords="offset points", fontsize=6.5, zorder=7,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))
    for k, (x, y, nm) in EXT.items():
        ax.plot(x, y, "D", color="#ffd92f", mec="k", mew=0.5, ms=5, zorder=6)
        eoff = {"SANDH": (-52, 3), "46087": (-20, 6), "NEAH": (-48, -9), "FHAR": (5, -9), "PANG": (4, -10)}
        ax.annotate(nm, (x, y), xytext=eoff.get(k, (6, -10)), textcoords="offset points", fontsize=6.3, color="#444", zorder=7,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))
    roff = {"VJOR": (-8, 6), "VROC": (-12, -11), "VATK": (5, 2), "VSPT": (5, 0), "VCOL": (5, -2), "VGPT": (5, -6)}
    for k in ("VJOR", "VROC", "VATK", "VSPT", "VCOL", "VGPT"):
        x, y = lib.site_xy(k)
        ax.plot(x, y, "^", color="k", ms=5, zorder=6)
        ax.annotate(k, (x, y), xytext=roff[k], textcoords="offset points", fontsize=6, fontweight="bold", zorder=7,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))
    ax.plot([], [], "o", color=S.RED, mec="k", label="ONC cabled / moored sites"); ax.plot([], [], "^", color="k", label="ONC radar sites")
    ax.plot([], [], "D", color="#ffd92f", mec="k", label="public stations (NOAA, ECCC, DFO)")
    ax.legend(loc="lower left", fontsize=6.5, markerscale=1.5)
    ax.annotate("Fraser River at Hope →\n(08MF005, 150 km upstream)", (-122.45, 49.62), fontsize=6.3, ha="right", color="#555")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"What is observed (radar cells with > 30 % data return in {year})")
    S.save(fig, os.path.join(out, "fig_inventory_map.png"))
    return {}


def coverage():
    rows = []
    def months_from(paths):
        return sorted(pd.Timestamp(os.path.basename(p)[:7] + "-01") for p in paths)
    for tag, lab in [("JFCS", "HF radar JFCS"), ("SOGCS", "HF radar SOGCS"), ("PRCS", "HF radar Prince Rupert")]:
        rows.append((lab, "ONC", months_from(glob.glob(os.path.join(lib.DATA, "radar", tag, "*.npz")))))
    for loc in ("AS04", "JF2C", "SCVIP", "SEVIP"):
        rows.append((f"{loc} ADCP profiles", "ONC", months_from(glob.glob(os.path.join(lib.DATA, "adcp", loc, "*.nc")))))
    for d in sorted(glob.glob(os.path.join(lib.DATA, "scalar", "*"))):
        name = os.path.basename(d)
        X = lib.scalar(*name.split("_", 1))
        if X is None or X.empty:
            continue
        m = X.resample("MS").count().iloc[:, 0]
        rows.append((name.replace("_", " ").replace("OXYSENSOR", "O₂").replace("ADCP2MHZ", "ADCP T"), "ONC", list(m[m > 0].index)))
    def ext(lab, s):
        if s is not None:
            m = s.resample("MS").count(); rows.append((lab, "public", list(m[m > 0].index)))
    try:
        ext("Fraser at Hope", lib.fraser()["Q"]["2005":])
        ext("Neah Bay sea level", lib.sealevel(9443090)["wl_m"]); ext("Friday Harbor sea level", lib.sealevel(9449880)["wl_m"])
        ext("NDBC 46087", lib.ndbc("46087")["WSPD"]); ext("Sand Heads wind", lib.sandheads_wind()["WSPD"])
    except Exception:
        pass
    return rows


def fig_coverage(out):
    rows = [r for r in coverage() if r[2]]
    fig, ax = plt.subplots(figsize=(7.2, 0.19 * len(rows) + 0.9))
    for i, (lab, src, ms) in enumerate(rows):
        col = S.BLUE if src == "ONC" else "#e6ab02"
        ax.barh([i] * len(ms), [31] * len(ms), left=ms, height=0.7, color=col, lw=0)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=6.3); ax.invert_yaxis()
    ax.set_xlim(pd.Timestamp("2008-01-01"), pd.Timestamp.today() + pd.Timedelta(days=60))
    ax.axvspan(pd.Timestamp("2026-01-01"), pd.Timestamp.today(), color="#fee08b", alpha=0.4, lw=0)
    ax.set_title("Months with data in the harvested archive (blue: ONC; gold: public)")
    S.save(fig, os.path.join(out, "fig_coverage.png"))
    return {"cov_nseries": len(rows)}


def build(out):
    M = {}
    for f in (fig_map, fig_coverage):
        try:
            M.update(f(out))
        except Exception as e:
            print(f"inventory {f.__name__}: {type(e).__name__}: {e}")
    return M
