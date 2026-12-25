"""Build every figure and the HTML pages of docs/salish/ from the harvested data.

Usage (GitHub Actions or locally):
    SALISH_DATA=data python salish/build_site.py
Pages are HTML fragments in salish/pages/ ; {{key}} is replaced by the number of the same name
computed by the figure modules (see metrics.json). Interpretation text is written by hand and
carries its review date; numbers inside it update every week.
"""
import os, sys, re, json, glob, shutil, datetime as dt
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import style, lib

ROOT = os.path.dirname(HERE)
OUT = os.environ.get("SALISH_OUT", os.path.join(ROOT, "docs", "salish"))
FIG = os.path.join(OUT, "fig")

NAV = [("index.html", "Home"), ("science.html", "Science highlights"), ("bulletin.html", "Ocean report"), ("findings2026.html", "2026 findings"), ("background.html", "Background"), ("drivers.html", "Drivers"),
       ("surface-deep.html", "Surface ↔ deep"), ("elnino.html", "El Niño 2026–27"),
       ("renewal.html", "Renewal & oxygen"), ("fraser.html", "Fraser & SoG surface"),
       ("open.html", "Open questions"), ("news.html", "HF radar news"), ("learning.html", "From the literature"), ("data.html", "Data for users"), ("changes.html", "Change log")]

CSS = """
table.bull{border-collapse:collapse;font-family:Helvetica,Arial,sans-serif;font-size:12.5px;width:100%}table.bull td,table.bull th{border-bottom:1px solid #ddd;padding:4px 6px;text-align:left;vertical-align:top}tr.hi td{background:#fde4e1}tr.lo td{background:#dfe9f7}tr.mid td{background:#fbf3dc}.status{background:#f4f4f4;border-left:4px solid #b2182b;padding:8px 12px;font-family:Helvetica,Arial,sans-serif;font-size:14px}.small{font-size:13px;color:#555}
body{font-family:Georgia,'Times New Roman',serif;max-width:980px;margin:0 auto;padding:0 18px 60px;color:#222;line-height:1.55;font-size:16px}
nav{font-family:Helvetica,Arial,sans-serif;font-size:13px;border-bottom:1px solid #ccc;padding:10px 0;margin-bottom:18px;position:sticky;top:0;background:#fff;z-index:2}
nav a{margin-right:14px;color:#2166ac;text-decoration:none}nav a.on{color:#000;font-weight:bold}
h1{font-size:26px;margin:.4em 0 .2em}h2{font-size:20px;margin-top:1.8em;border-bottom:1px solid #eee}
h3{font-size:16px;margin:1.2em 0 .3em;font-family:Helvetica,Arial,sans-serif}
figure{margin:18px 0}figure img{width:100%;border:1px solid #eee}
figcaption{font-size:14px;color:#333;margin-top:6px}
.meta{font-family:Helvetica,Arial,sans-serif;font-size:12px;color:#666}
.key{background:#f6f8fb;border-left:4px solid #2166ac;padding:10px 16px;margin:14px 0}
.warn{background:#fff6e6;border-left:4px solid #e08214;padding:8px 14px;font-size:14px}
.static{font-family:Helvetica,Arial,sans-serif;font-size:11px;color:#b35806;font-weight:bold}
.cards{display:flex;flex-wrap:wrap;gap:12px;margin:12px 0}
.card{flex:1 1 210px;border:1px solid #ddd;border-radius:6px;padding:10px 12px;font-family:Helvetica,Arial,sans-serif;font-size:13px}
.card b{display:block;font-size:20px;margin:4px 0}
.card.hot{border-color:#b2182b}.card.hot b{color:#b2182b}
table{border-collapse:collapse;font-size:14px;margin:10px 0}td,th{border:1px solid #ddd;padding:4px 8px;text-align:left}
.refs li{font-size:14px;margin-bottom:4px}
"""


def page(fname, title, body, built):
    nav = "".join(f'<a href="{h}" class="{"on" if h == fname else ""}">{t}</a>' for h, t in NAV)
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{title} — Salish Sea observations</title>
<style>{CSS}</style></head><body><nav>{nav}</nav>{body}
<p class="meta">Ocean Networks Canada observations, with NOAA, ECCC and DFO public data. Figures and the numbers in the text are
rebuilt automatically from the data twice a week (Mondays and Thursdays); the interpretation was written by hand on the date shown on each page.
Built {built}.</p></body></html>"""


def fill(text, M):
    def rep(m):
        v = M.get(m.group(1))
        return "—" if v is None else str(v)
    return re.sub(r"\{\{(\w+)\}\}", rep, text)


def run_figures():
    style.apply()
    os.makedirs(FIG, exist_ok=True)
    import fig_elnino, fig_twolayer, fig_deep, fig_surface, fig_drivers, fig_inventory, fig_bulletin, fig_events, fig_catalog, fig_renewal_events, fig_wavelet, fig_pathway, fig_offshore, fig_spice_oxygen, fig_wind_response, fig_oxygen_solubility, fig_vorticity_s1k1
    M = {}
    for mod in (fig_bulletin, fig_events, fig_elnino, fig_twolayer, fig_deep, fig_surface, fig_drivers, fig_inventory, fig_catalog, fig_renewal_events, fig_wavelet, fig_pathway, fig_offshore, fig_spice_oxygen, fig_wind_response, fig_oxygen_solubility, fig_vorticity_s1k1):
        try:
            M.update(mod.build(FIG))
        except Exception as e:
            print(f"{mod.__name__} failed: {type(e).__name__}: {e}")
    return M


def freshness(M):
    """Last date of each input series, for the home page and the data page."""
    import pandas as pd
    rows = []
    def add(name, s):
        if s is not None and len(s.dropna()):
            rows.append((name, s.dropna().index.max().strftime("%Y-%m-%d")))
    try:
        add("HF radar, Juan de Fuca (JFCS)", lib.jdf_outflow_hourly("box")["along"])
        add("HF radar, Strait of Georgia (SOGCS)", lib.sog_outflow_hourly()["along"])
    except Exception:
        pass
    for loc, cat, col in [("SCVIP", "CTD", "temperature"), ("SEVIP", "CTD", "temperature"), ("SCVIP", "OXYSENSOR", "oxygen_corrected"),
                          ("SEVIP", "OXYSENSOR", "oxygen_corrected"), ("AS04", "CTD", "temperature"), ("JF2C", "CTD", "temperature"),
                          ("AS04", "ADCP2MHZ", "temperature"), ("JF2C", "ADCP2MHZ", "temperature")]:
        try:
            add(f"{loc} {cat.lower()} ({col})", lib.scalar(loc, cat, col))
        except Exception:
            pass
    for loc in ("AS04", "JF2C", "SCVIP", "SEVIP"):
        fs = sorted(glob.glob(os.path.join(lib.DATA, "adcp", loc, "*.nc")))
        if fs:
            rows.append((f"{loc} ADCP profiles (monthly files)", f"{os.path.basename(fs[0])[:7]} … {os.path.basename(fs[-1])[:7]} ({len(fs)} months)"))
    try:
        add("Fraser River at Hope", lib.fraser()["Q"])
        add("Neah Bay sea level", lib.sealevel(9443090)["wl_m"])
        add("NDBC 46087 wind", lib.ndbc("46087")["WSPD"])
    except Exception:
        pass
    return rows


def news_rows():
    import csv, html
    p = os.path.join(HERE, "news", "hf_radar_news.csv")
    if not os.path.exists(p):
        return ""
    rows = sorted(csv.DictReader(open(p, encoding="utf-8")), key=lambda r: r["date"], reverse=True)
    e = html.escape
    return "".join(f'<tr><td>{e(r["date"])}</td><td>{e(r["region"])}</td><td>{e(r["item"])}</td>'
                   f'<td><a href="{e(r["url"])}">{e(r["source_title"])}</a></td></tr>' for r in rows)


def lit_rows():
    import csv, html
    p = os.path.join(HERE, "news", "literature_updates.csv")
    if not os.path.exists(p):
        return ""
    rows = sorted(csv.DictReader(open(p, encoding="utf-8")), key=lambda r: r["date_read"], reverse=True)
    e = html.escape
    return "".join(f'<tr><td>{e(r["date_read"])}</td><td>{e(r["topic"])}</td><td><a href="{e(r["doi_or_url"])}">{e(r["citation"])}</a></td>'
                   f'<td>{e(r["finding"])}</td></tr>' for r in rows)


def methods_rows():
    import csv, html
    p = os.path.join(HERE, "news", "methods_backlog.csv")
    if not os.path.exists(p):
        return ""
    rows = sorted(csv.DictReader(open(p, encoding="utf-8")), key=lambda r: (not r["status"].startswith("done"), r["date"]), reverse=False)
    e = html.escape
    def src(r):
        return f'<a href="{e(r["source_url"])}">{e(r["source"])}</a>' if r["source_url"] else e(r["source"])
    return "".join(f'<tr class="{"lo" if r["status"].startswith("done") else ""}"><td>{e(r["date"])}</td><td>{src(r)}</td><td>{e(r["idea"])}</td>'
                   f'<td>{e(r["onc_application"])}</td><td>{e(r["status"])}</td></tr>' for r in rows)


def main():
    built = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    M = run_figures()
    M["built"] = built
    rows = freshness(M)
    os.makedirs(OUT, exist_ok=True)
    json.dump(M, open(os.path.join(OUT, "metrics.json"), "w"), indent=1, default=str)
    # change log: append this build's key numbers
    hist = os.path.join(OUT, "metrics_history.jsonl")
    with open(hist, "a") as f:
        f.write(json.dumps({"built": built, **{k: M[k] for k in sorted(M) if isinstance(M[k], (int, float))}}, default=str) + "\n")
    # static V4-report figures
    src = os.path.join(HERE, "static")
    if os.path.isdir(src):
        dst = os.path.join(OUT, "static"); os.makedirs(dst, exist_ok=True)
        for f in glob.glob(os.path.join(src, "*.png")):
            shutil.copy2(f, dst)
    M["freshness_rows"] = "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in rows)
    M["changes_rows"] = changes_table(hist)
    M["news_rows"] = news_rows()
    M["lit_rows"] = lit_rows()
    M["methods_rows"] = methods_rows()
    for p in sorted(glob.glob(os.path.join(HERE, "pages", "*.html"))):
        raw = open(p).read()
        m = re.match(r"<!--\s*(\S+)\s*\|\s*(.*?)\s*-->", raw)
        fname, title = m.group(1), m.group(2)
        open(os.path.join(OUT, fname), "w").write(page(fname, title, fill(raw[m.end():], M), built))
    print("built", len(glob.glob(os.path.join(OUT, "*.html"))), "pages,", len(glob.glob(os.path.join(FIG, "*.png"))), "figures")


def changes_table(hist, keys=None):
    rows = [json.loads(l) for l in open(hist)] if os.path.exists(hist) else []
    keys = keys or [("out_son_2026", "JdF Sep–Nov outflow 2026 (cm/s)"), ("out_nov_2026", "JdF Nov outflow 2026 (cm/s)"),
                    ("SCVIP_T_last", "SCVIP 300 m temperature (°C)"), ("SCVIP_O2_last", "SCVIP 300 m oxygen (mL/L)"),
                    ("ONI_last", "ONI"), ("ev_surge_peak", "Neah Bay non-tidal peak (cm)"), ("tl_jf2c_mean", "JF2C mean flow (cm/s)")]
    head = "<tr><th>Built</th>" + "".join(f"<th>{l}</th>" for _, l in keys) + "</tr>"
    body = "".join("<tr><td>" + r["built"] + "</td>" + "".join(f"<td>{r.get(k, '—')}</td>" for k, _ in keys) + "</tr>" for r in rows[::-1][:60])
    return f"<table>{head}{body}</table>"


if __name__ == "__main__":
    main()
