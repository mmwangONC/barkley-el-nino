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


# ------------------------------------------------ 2027 watch: the year after a strong El Niño
ANALOGS = {2026: S.RED, 2015: S.BLUE, 2009: S.GREEN, 1997: S.PURPLE}     # El Niño year Y0 (the watch year is Y0+1); 2009-10 moderate


def _aligned(s, y0, months=24):
    """Daily series from 1 Jan of y0 for `months` months, indexed by day since 1 Jan y0."""
    a = pd.Timestamp(f"{y0}-01-01"); b = a + pd.DateOffset(months=months) - pd.Timedelta(days=1)
    x = s[a:b]
    return pd.Series(x.values, index=(x.index - a).days)


def watch_metrics(T, O2, sig, Q, bk):
    """Spring indicators of deep-water renewal and freshet in year y (the year after El Niño)."""
    def spring(y):
        r = {}
        t = T[f"{y}-04":f"{y}-07"]; o = O2[f"{y}-05":f"{y}-06"]; g = sig[f"{y}-01":f"{y}-04"]
        r["Tmin"] = float(t.rolling(7, min_periods=4).mean().min()) if t.notna().sum() > 60 else np.nan
        r["O2"] = float(o.mean()) if o.notna().sum() > 30 else np.nan
        r["sig"] = float(g.mean()) if g.notna().sum() > 60 else np.nan
        q = Q[f"{y}-03":f"{y}-08"]
        r["Qpk"] = float(q.max()) if q.notna().sum() > 120 else np.nan
        r["Qday"] = q.idxmax().strftime("%d %b") if q.notna().sum() > 120 else ""
        bky = bk[f"{y}-01-01":f"{y}-12-31"] if bk is not None else None
        if bky is not None and len(bky) > 200:
            x = bky.fillna(0).cumsum(); r["bk"] = x[: f"{y}-07-31"].idxmin().strftime("%d %b")
        else:
            r["bk"] = ""
        return r
    return spring


def fig_watch(out):
    from fig_deep import bakun
    d, _ = deep("SCVIP")
    T, O2, sig = d["T"], d["O2"], d["sig"]
    Q = lib.fraser()["Q"].astype(float)
    bk = bakun()
    nd = lib.neap_days()
    neaps27 = nd[(nd >= pd.Timestamp("2027-02-01")) & (nd <= pd.Timestamp("2027-07-31"))]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.4), sharex=True, gridspec_kw=dict(hspace=0.35, wspace=0.3))
    panels = [(T, "Strait of Georgia 300 m temperature (°C)", (2008, 2025)), (O2, "Strait of Georgia 300 m oxygen (mL/L)", (2008, 2025)),
              (sig, "Strait of Georgia 300 m σθ (kg/m³)", (2008, 2025)), (Q, "Fraser River at Hope (m³/s)", (1991, 2020))]
    for ax, (s, ttl, base) in zip(axs.flat, panels):
        sm = s.rolling(7, center=True, min_periods=3).mean()
        cl = lib.doy_clim(sm, base)
        c2 = pd.concat([lib.on_year(cl, 2001), lib.on_year(cl, 2002)])      # two generic years
        x = (c2.index - pd.Timestamp("2001-01-01")).days
        ax.fill_between(x, c2["lo"], c2["hi"], color=S.BAND, lw=0)
        ax.plot(x, c2["mean"], color=S.CLIM, lw=0.8)
        for y0, col in ANALOGS.items():
            a = _aligned(sm, y0)
            if a.notna().sum() < 30:
                continue
            lab = f"{y0}–{str(y0 + 1)[2:]}" + (" (to date)" if y0 == 2026 else " (moderate)" if y0 == 2009 else "")
            ax.plot(a.index, a.values, color=col, lw=1.3 if y0 == 2026 else 0.9, label=lab, ls=":" if y0 == 2009 else "-")
        if s is not Q:                                                        # 2027 neap tides: the renewal watch windows
            for t in neaps27:
                ax.axvline((t - pd.Timestamp("2026-01-01")).days, color=S.GREY, lw=0.5, ls=(0, (1, 2)), zorder=2.5)
        ax.axvspan(365 + 90, 365 + 212, color="#fdf3d8", zorder=0)          # Apr–Jul of the watch year
        ax.set_title(ttl, fontsize=8.5)
        ax.set_xticks([0, 90, 181, 273, 365, 455, 546, 638]); ax.set_xticklabels(["Jan", "Apr", "Jul", "Oct"] * 2)
        ax.tick_params(labelsize=7)
    axs[0, 0].legend(loc="lower left", fontsize=6.5); axs[1, 1].legend(loc="upper right", fontsize=6.5)
    for ax in axs[1]:
        ax.set_xlabel("El Niño year (left half) and the year after (right half)", fontsize=7)
    fig.suptitle("The year after El Niño: 2026–27 against 2015–16, 2009–10 and 1997–98 (yellow: spring season; dotted lines: 2027 neap tides)", fontsize=8.5, y=0.995)
    S.save(fig, os.path.join(out, "fig_watch.png"))
    # table: spring of the year after El Niño
    spring = watch_metrics(T, O2, sig, Q, bk)
    yrs = {y: spring(y) for y in range(2009, 2027)}
    clim = {k: float(np.nanmean([v[k] for y, v in yrs.items() if y <= 2025])) for k in ("Tmin", "O2", "sig", "Qpk")}
    r16, r27, r98, r10 = spring(2016), spring(2027), spring(1998), spring(2010)
    from fig_renewal_events import detect, spring_coverage
    Ev, _, _ = detect(d)
    def nev(y):
        if spring_coverage(d, y) < 0.6 and y != 2027:
            return "—"
        n = int(((Ev.index.year == y) & (Ev["season"] == "spring")).sum())
        return f"{n}" + (" (partial data)" if spring_coverage(d, y) < 0.8 and y != 2027 else "")
    ev_norm = np.median([int(((Ev.index.year == y) & (Ev["season"] == "spring")).sum()) for y in range(2009, 2026) if spring_coverage(d, y) >= 0.8])
    bdays = [pd.Timestamp(f"2001-{v['bk']}") if False else pd.to_datetime(v["bk"] + " 2001", format="%d %b %Y").dayofyear
             for y, v in yrs.items() if y <= 2025 and v["bk"]]
    bk_norm = (pd.Timestamp("2001-01-01") + pd.Timedelta(days=int(np.median(bdays)) - 1)).strftime("%d %b") if bdays else ""
    def f(v, d=2):
        return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"
    status = "waiting: the spring season (April–July 2027) has not started" if pd.Timestamp.now() < pd.Timestamp("2027-04-01") else "in progress"
    q = lambda r: f"{f(r['Qpk'], 0)} ({r['Qday']})" if r["Qday"] else "—"
    rows = [("Spring renewal events at 300 m, Feb–Jul (count)", f"{ev_norm:.0f} (median)", nev(2016), nev(2010), "no data (record starts 2008)", nev(2027),
             "Renewal comes in about 10-day pulses, usually 0–3 days after a neap tide (Section 2 of the Renewal page)."),
            ("Lowest 7-day temperature at 300 m, Apr–Jul (°C)", f(clim["Tmin"]), f(r16["Tmin"]), f(r10["Tmin"]), "no data", f(r27["Tmin"]),
             "Cold spring renewal water normally lowers the 300 m temperature each spring."),
            ("Mean oxygen at 300 m, May–Jun (mL/L)", f(clim["O2"]), f(r16["O2"]), f(r10["O2"]), "no data", f(r27["O2"]), "The spring renewal is the main oxygen refill of the deep basin."),
            ("Mean σθ at 300 m, Jan–Apr (kg/m³)", f(clim["sig"]), f(r16["sig"]), f(r10["sig"]), "no data", f(r27["sig"]), "Light deep water before spring makes renewal easier; very light water means the previous autumn renewal was weak."),
            ("Fraser freshet peak, highest daily flow (m³/s, date)", f(clim["Qpk"], 0), q(r16), q(r10), q(r98),
             f"{f(r27['Qpk'], 0)} {('(' + r27['Qday'] + ')') if r27['Qday'] else ''}", "A low, early freshet weakens the estuarine exchange that drives inflow."),
            ("Bakun spring transition (date)", f"{bk_norm} (median)", r16["bk"], r10["bk"] or "—", r98["bk"] or "no data", r27["bk"] or "—", "A late or weak upwelling season supplies less dense water at the sills.")]
    html = ('<table class="bull"><tr><th>Indicator</th><th>Normal (2009–2025)</th><th>2016, after the strong 2015–16 El Niño</th><th>2010, after the moderate 2009–10 El Niño</th>'
            '<th>1998, after the strong 1997–98 El Niño</th><th>2027 so far</th><th>Why it matters</th></tr>' +
            "".join(f"<tr><td>{a}</td><td>{b}</td><td>{c}</td><td>{x}</td><td>{d_}</td><td>{e}</td><td>{g}</td></tr>" for a, b, c, x, d_, e, g in rows) + "</table>")
    now = d.dropna(how="all").index.max()
    M = dict(watch_table=html, watch_status=status,
             w_T_now=f(float(T.dropna().iloc[-7:].mean())), w_T_dec2015=f(float(T["2015-12"].mean())), w_T_clim_dec=f(float(T[T.index.month == 12]["2008":"2025"].mean())),
             w_sig_now=f(float(sig.dropna().iloc[-7:].mean())), w_sig_dec2015=f(float(sig["2015-12"].mean())),
             w_sig_son2026=f(float(sig["2026-09":"2026-11"].mean())), w_sig_son_clim=f(float(sig[sig.index.month.isin([9, 10, 11])]["2008":"2025"].mean())),
             w_O2_spr2016=f(r16["O2"]), w_O2_clim=f(clim["O2"]), w_T_min2016=f(r16["Tmin"]), w_T_minclim=f(clim["Tmin"]),
             w_sig_spr2016=f(r16["sig"]), w_sig_clim=f(clim["sig"]), w_Q2016=f(r16["Qpk"], 0), w_Q2016_day=r16["Qday"], w_Qclim=f(clim["Qpk"], 0),
             w_O2_spr2010=f(r10["O2"]), w_neaps27=", ".join(t.strftime("%d %b") for t in neaps27),
             w_asof=now.strftime("%d %b %Y"))
    return M


_build_core = build


def build(out):
    M = _build_core(out)
    try:
        M.update(fig_watch(out))
    except Exception as e:
        import traceback; traceback.print_exc()
        print("bulletin watch:", e)
    return M
