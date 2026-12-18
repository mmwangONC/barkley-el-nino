"""Bulletin page: current conditions (last 7 days) against the same dates in earlier years, and a
90-day picture of the key indicators. Built on every site update (twice a week)."""
import os, json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import lib, style as S
from fig_deep import deep

WIN = 7     # days in the "current" window


def _scalar_daily(loc, cat, col, lo, hi):
    X = lib.scalar(loc, cat, col)
    if X is None:
        return None
    s = X.resample("D").mean()
    return s.where(s.between(lo, hi))


def indicators():
    """name -> (daily series, base years, unit, decimals, short label for posts)."""
    I = {}
    s = _scalar_daily("NCBC", "CTD", "temperature", 3, 12)
    if s is not None:
        I["Barkley slope 396 m temperature"] = (s, (2009, 2025), "°C", 2, "temperature at 396 m on the slope off Barkley Sound")
    s = _scalar_daily("BACND", "OXYSENSOR", "oxygen_corrected", 0.05, 6)
    if s is not None:
        I["Barkley slope 643 m oxygen"] = (s, (2009, 2025), "mL/L", 2, "oxygen at 643 m on the slope off Barkley Sound")
    s = _scalar_daily("FGPPN", "CTD", "temperature", 4, 20)
    if s is not None:
        I["Folger Passage 25 m temperature"] = (s, (2012, 2025), "°C", 2, "temperature at 25 m in Folger Passage")
    try:
        d, _ = deep("SCVIP")
        I["Strait of Georgia 300 m temperature"] = (d["T"], lib.BASE_DEEP, "°C", 2, "temperature at 300 m in the central Strait of Georgia")
        I["Strait of Georgia 300 m oxygen"] = (d["O2"], lib.BASE_DEEP, "mL/L", 2, "oxygen at 300 m in the central Strait of Georgia")
    except Exception as e:
        print("bulletin deep:", e)
    try:
        I["Neah Bay non-tidal sea level"] = (lib.nontidal_daily("9443090"), (2014, 2025), "cm", 1, "non-tidal sea level at Neah Bay, at the mouth of Juan de Fuca Strait")
    except Exception as e:
        print("bulletin sea level:", e)
    try:
        from fig_elnino import jdf_daily
        j = jdf_daily("box")
        I["Juan de Fuca surface outflow"] = (j, lib.BASE_JDF, "cm/s", 1, "surface outflow in Juan de Fuca Strait measured by HF radar")
    except Exception as e:
        print("bulletin jdf:", e)
    try:
        f = lib.fraser()["Q"].astype(float)
        I["Fraser River at Hope"] = (f, (1991, 2020), "m³/s", 0, "Fraser River flow at Hope")
    except Exception as e:
        print("bulletin fraser:", e)
    return I


def window_stats(s, base, end):
    """Mean of the last WIN days to `end` and the same calendar window in each base year."""
    a = end - pd.Timedelta(days=WIN - 1)
    cur = s[a:end]
    if cur.notna().sum() < WIN // 2 + 1:
        return None
    x = float(cur.mean())
    past = {}
    for y in range(base[0], base[1] + 1):
        if y == end.year:
            continue
        try:
            aa, ee = a.replace(year=y - (end.year - a.year)), end.replace(year=y)
        except ValueError:
            continue
        w = s[aa:ee]
        if w.notna().sum() >= WIN // 2 + 1:
            past[y] = float(w.mean())
    if len(past) < 3:
        return None
    v = np.array(list(past.values()))
    rank_hi = int((v > x).sum()) + 1                       # 1 = highest
    n = len(v) + 1
    return dict(value=x, mean=float(v.mean()), sd=float(v.std(ddof=1)), lo=float(v.min()), hi=float(v.max()),
                lo_year=min(past, key=past.get), hi_year=max(past, key=past.get), rank_hi=rank_hi, n=n,
                z=float((x - v.mean()) / v.std(ddof=1)) if v.std(ddof=1) > 0 else 0.0,
                start=a.strftime("%d %b"), end=end.strftime("%d %b %Y"))


def flag(st):
    if st["rank_hi"] == 1:
        return "record high", "hi"
    if st["rank_hi"] == st["n"]:
        return "record low", "lo"
    if st["z"] >= 1.5:
        return "well above normal", "hi"
    if st["z"] <= -1.5:
        return "well below normal", "lo"
    if abs(st["z"]) >= 0.75:
        return ("above" if st["z"] > 0 else "below") + " normal", "mid"
    return "near normal", "ok"


def enso_text():
    out = {}
    try:
        oni = [l.split() for l in open(os.path.join(lib.DATA, "indices", "oni.ascii.txt")) if l.strip() and not l.startswith("SEAS")]
        out["oni"] = (oni[-1][0], oni[-1][1], float(oni[-1][3]))
        roni = [l.split() for l in open(os.path.join(lib.DATA, "indices", "RONI.ascii.txt")) if l.strip()[:1].isalpha() and l.split()[0] != "SEAS"]
        out["roni"] = (roni[-1][0], roni[-1][1], float(roni[-1][2]))
    except Exception as e:
        print("bulletin enso:", e)
    return out


def build(out):
    I = indicators()
    rows, M, series = [], {}, {}
    for name, (s, base, unit, dec, short) in I.items():
        s = s.dropna()
        if s.empty:
            continue
        end = s.index.max().normalize()
        st = window_stats(s, base, end)
        if st is None:
            continue
        txt, cls = flag(st)
        st.update(name=name, unit=unit, dec=dec, flag=txt, cls=cls, short=short, base=f"{base[0]}–{base[1]}",
                  stale=(pd.Timestamp.now().normalize() - end).days)
        rows.append(st); series[name] = (s, base)
    # ------------------------------------------------ 90-day figure, six key panels
    keys = [k for k in ["Barkley slope 396 m temperature", "Folger Passage 25 m temperature", "Barkley slope 643 m oxygen",
                        "Neah Bay non-tidal sea level", "Juan de Fuca surface outflow", "Strait of Georgia 300 m temperature"] if k in series]
    fig, axs = plt.subplots(len(keys) // 2 + len(keys) % 2, 2, figsize=(7.2, 1.9 * ((len(keys) + 1) // 2)), squeeze=False,
                            gridspec_kw=dict(hspace=0.55, wspace=0.28))
    now = max(r["end"] for r in rows) if rows else ""
    for ax, k in zip(axs.flat, keys):
        s, base = series[k]
        sm = s.rolling(3, center=True, min_periods=1).mean() if "outflow" in k or "sea level" in k else s
        t1 = s.index.max(); t0 = t1 - pd.Timedelta(days=90)
        clim = lib.doy_clim(sm, base)
        cy = pd.concat([lib.on_year(clim, y) for y in sorted({t0.year, t1.year})])[t0:t1]
        ax.fill_between(cy.index, cy["lo"], cy["hi"], color=S.BAND, lw=0, label=f"{base[0]}–{base[1]} 10–90 %")
        ax.plot(cy.index, cy["mean"], color=S.CLIM, lw=0.8)
        ax.plot(sm[t0:t1].index, sm[t0:t1], color=S.RED, lw=1.2)
        u = next(r["unit"] for r in rows if r["name"] == k)
        ax.set_title(f"{k} ({u})", fontsize=8)
        ax.xaxis.set_major_locator(mdates.MonthLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.tick_params(labelsize=7)
    for ax in list(axs.flat)[len(keys):]:
        ax.set_visible(False)
    axs.flat[0].legend(loc="upper left", fontsize=6.5)
    fig.suptitle("Last 90 days (red) against the same dates in earlier years (grey band, black mean)", fontsize=9, y=0.995)
    S.save(fig, os.path.join(out, "fig_bulletin.png"))
    # ------------------------------------------------ table html + shareable statements
    tr = []
    for r in rows:
        f = f"{{:.{r['dec']}f}}"
        tr.append(f'<tr class="{r["cls"]}"><td>{r["name"]}</td><td>{r["start"]}–{r["end"]}</td><td><b>{f.format(r["value"])}</b> {r["unit"]}</td>'
                  f'<td>{f.format(r["mean"])} ({f.format(r["lo"])} to {f.format(r["hi"])})</td><td>{r["rank_hi"]} of {r["n"]}</td>'
                  f'<td>{r["flag"]}</td><td>{r["base"]}</td></tr>')
    table = ('<table class="bull"><tr><th>Indicator</th><th>Last 7 days</th><th>Value</th><th>Same dates, earlier years: mean (min to max)</th>'
             '<th>Rank (1 = highest)</th><th>Status</th><th>Years compared</th></tr>' + "".join(tr) + "</table>")
    share = []
    for r in rows:
        f = f"{{:.{r['dec']}f}}"
        yrs = r["n"]
        if r["cls"] in ("hi", "lo"):
            if r["flag"].startswith("record"):
                word = "highest" if r["cls"] == "hi" else "lowest"
                share.append(f"The {r['short']} averaged {f.format(r['value'])} {r['unit']} over {r['start']}–{r['end']}, the {word} for these dates "
                             f"in {yrs} years of record (previous {word}: {f.format(r['hi'] if r['cls'] == 'hi' else r['lo'])} {r['unit']} in "
                             f"{r['hi_year'] if r['cls'] == 'hi' else r['lo_year']}).")
            else:
                d = r["value"] - r["mean"]
                share.append(f"The {r['short']} averaged {f.format(r['value'])} {r['unit']} over {r['start']}–{r['end']}, "
                             f"{f.format(abs(d))} {r['unit']} {'above' if d > 0 else 'below'} the {r['base']} average for these dates "
                             f"({['', 'highest', '2nd highest', '3rd highest'][r['rank_hi']] if r['rank_hi'] <= 3 else 'rank ' + str(r['rank_hi'])}"
                             f" of {r['n']} years).")
    E = enso_text()
    enso = ""
    if "oni" in E:
        enso = (f"Oceanic Niño Index {E['oni'][0]} {E['oni'][1]}: {E['oni'][2]:+.2f} °C" +
                (f"; relative ONI (tropical warming removed): {E['roni'][2]:+.2f} °C" if "roni" in E else "") + ".")
    stale = [r["name"] for r in rows if r["stale"] > 10]
    # changes since the previous bulletin (a build with an earlier data date)
    hp = os.path.join(os.path.dirname(os.path.abspath(out)), "bulletin_history.jsonl")
    prev = None
    if os.path.exists(hp):
        for line in open(hp):
            h = json.loads(line)
            if h.get("asof") != now:
                prev = h
    chg = []
    if prev:
        pv = {r["name"]: r for r in prev["rows"]}
        for r in rows:
            q = pv.get(r["name"])
            if not q:
                continue
            f = f"{{:.{r['dec']}f}}"
            if q["flag"] != r["flag"]:
                chg.append(f"{r['name']}: {q['flag']} → <b>{r['flag']}</b> ({f.format(q['value'])} → {f.format(r['value'])} {r['unit']}).")
            elif abs(r["value"] - q["value"]) > 0.5 * r["sd"]:
                chg.append(f"{r['name']}: {f.format(q['value'])} → {f.format(r['value'])} {r['unit']} (still {r['flag']}).")
    M_chg = ("<p>Compared with the bulletin for data to " + prev["asof"] + ":</p><ul>" + "".join(f"<li>{c}</li>" for c in chg) + "</ul>"
             if prev and chg else ("<p>No indicator changed status since the bulletin for data to " + prev["asof"] + ".</p>" if prev else
                                   "<p>First bulletin; changes will be listed from the next update.</p>"))
    entry = dict(asof=now, rows=[{k: r[k] for k in ("name", "value", "flag", "unit", "dec", "sd")} for r in rows])
    hist = [json.loads(l) for l in open(hp)] if os.path.exists(hp) else []
    hist = [h for h in hist if h.get("asof") != now] + [entry]
    with open(hp, "w") as fh:
        fh.write("".join(json.dumps(h) + "\n" for h in hist[-60:]))
    sp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "enso_status.txt")
    M["bull_cpc"] = open(sp).read().strip() if os.path.exists(sp) else ""
    M.update(bull_changes=M_chg, bull_table=table, bull_share="".join(f"<li>{t}</li>" for t in share) or "<li>No indicator is far outside its normal range this week.</li>",
             bull_enso=enso, bull_asof=now, bull_n=len(rows),
             bull_stale=("Data more than 10 days old: " + ", ".join(stale) + ".") if stale else "All indicators have data from the last 10 days.",
             bull_rows=json.dumps([{k: r[k] for k in ("name", "value", "mean", "rank_hi", "n", "flag", "end")} for r in rows]))
    return M
