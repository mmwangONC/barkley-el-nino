"""Deep-water renewal events at 300 m in the Strait of Georgia (ONC SCVIP), detected automatically.

An event is a day when daily sigma-theta rises more than 3 robust standard deviations above its 31-day running median
(robust SD = 1.4826 x the 365-day running median absolute deviation); days less than 8 days apart belong to one event.
For each event: onset date, density jump, temperature and oxygen change over the next 5 days against the running median,
season (spring = Feb-Jul, autumn = Aug-Jan) and days since the preceding neap tide at Friday Harbor (lib.neap_days).
Following Masson (2002) and Ayranci & Dashtgard (2020). The event table is published as data/renewal_events.csv.
"""
import os
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import lib, style as S
from fig_deep import deep

K, WIN, MINGAP = 3.0, 31, 7


def detect(D):
    s = D["sig"]
    med = s.rolling(WIN, center=True, min_periods=15).median()
    r = s - med
    rsd = (r - r.median()).abs().rolling(365, center=True, min_periods=120).median() * 1.4826
    hit = r > K * rsd
    on, last = [], None
    for t in hit[hit].index:
        if last is None or (t - last).days > MINGAP:
            on.append(t)
        last = t
    Tm = D["T"].rolling(WIN, center=True, min_periods=15).median()
    Om = D["O2"].rolling(WIN, center=True, min_periods=15).median()
    w = pd.Timedelta(days=5)
    E = pd.DataFrame(index=pd.DatetimeIndex(on, name="onset"))
    E["dsig"] = [r[t:t + w].max() for t in on]
    E["dT"] = [D["T"][t:t + w].mean() - Tm[t] for t in on]
    E["dO2"] = [D["O2"][t:t + w].mean() - Om[t] for t in on]
    E["season"] = np.where(E.index.month.isin([2, 3, 4, 5, 6, 7]), "spring", "autumn")
    return E, r, K * rsd


def spring_coverage(D, y):
    s = D["sig"][f"{y}-02-01":f"{y}-07-31"]
    return s.notna().sum() / 181.0


def build(out):
    D, _ = deep("SCVIP")
    E, r, thr = detect(D)
    neap = lib.neap_days()
    since = []
    for t in E.index:
        p = neap[neap <= t]
        since.append((t - p[-1]).days if len(p) and (t - p[-1]).days < 16 else np.nan)
    E["days_after_neap"] = since
    # publish the catalogue
    dd = os.path.join(out, "data"); os.makedirs(dd, exist_ok=True)
    E.round(3).to_csv(os.path.join(dd, "renewal_events.csv"))
    # spring counts per year (only years with >= 80 % of spring days)
    cov = {y: spring_coverage(D, y) for y in range(2009, pd.Timestamp.now().year + 1)}
    yrs = [y for y, v in cov.items() if v >= 0.6]                   # shown; 0.6-0.8 drawn pale (partial spring)
    sp = E[E["season"] == "spring"]
    cnt = pd.Series({y: int((sp.index.year == y).sum()) for y in yrs})
    dO2 = pd.Series({y: float(sp[sp.index.year == y]["dO2"].mean()) if (sp.index.year == y).any() else np.nan for y in yrs})
    ph = E["days_after_neap"].dropna()
    frac = float((ph <= 3).mean())
    spacing = [int(x) for y, g in sp.groupby(sp.index.year) for x in np.diff(g.index).astype("timedelta64[D]").astype(int)]

    fig = plt.figure(figsize=(7.2, 5.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.5, wspace=0.3)
    a = fig.add_subplot(gs[0, :]); b = fig.add_subplot(gs[1, 0]); c = fig.add_subplot(gs[1, 1])
    z0 = pd.Timestamp(f"{pd.Timestamp.now().year - 2}-01-01")
    rr = r[z0:]; tt = thr[z0:]
    a.plot(rr.index, rr.values * 1000, color=S.PURPLE, lw=0.7, label="σθ minus 31-day running median")
    a.plot(tt.index, tt.values * 1000, color=S.GREY, lw=0.6, ls="--", label="detection threshold (3 robust SD)")
    ez = E[z0:]
    a.scatter(ez.index, ez["dsig"] * 1000, color=np.where(ez["season"] == "spring", S.BLUE, S.ORANGE), s=14, zorder=3)
    for t in neap[(neap >= z0) & (neap <= rr.index.max())]:
        a.axvline(t, color=S.BAND, lw=0.5, zorder=0)
    a.set_ylabel("σθ residual (g/m³)"); a.legend(fontsize=6.5, loc="lower right", ncol=2, framealpha=0.9)
    a.set_title("Renewal events at 300 m (dots: blue spring, orange autumn; grey lines: neap tides at Friday Harbor)", fontsize=8.5)
    a.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y")); S.letter(a, "a", dx=-0.05)
    bins = np.arange(-0.5, 15.5, 1)
    b.hist(ph, bins=bins, color=S.PURPLE, alpha=0.85)
    b.axhline(len(ph) / 14.8, color=S.GREY, lw=0.8, ls="--", label="if unrelated to the tide")
    b.set_xlabel("Days after the preceding neap tide"); b.set_ylabel("Events")
    b.set_title(f"{100 * frac:.0f} % start 0–3 days after a neap (n = {len(ph)})", fontsize=8.5); b.legend(fontsize=6.5); S.letter(b, "b")
    col = [S.RED if y in (2010, 2016, 2027) else S.BLUE for y in cnt.index]
    from matplotlib.colors import to_rgba
    c.bar(cnt.index, cnt.values, width=0.7, color=[to_rgba(k, 1.0 if cov[y] >= 0.8 else 0.35) for k, y in zip(col, cnt.index)])
    for y in (2010, 2016):
        if y in cnt.index:
            c.annotate(str(y), (y, cnt[y]), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=6.5, color=S.RED)
    c.set_ylabel("Spring events (Feb–Jul)"); c.set_title("Spring events per year (red: after an El Niño; pale: partial data)", fontsize=8.5)
    c.tick_params(axis="x", labelsize=6.5, rotation=90); c.set_xticks(list(cnt.index)); S.letter(c, "c")
    S.save(fig, os.path.join(out, "fig_renewal_events.png"))

    nxt = neap[(neap > pd.Timestamp.now()) & (neap < pd.Timestamp("2027-08-01"))]
    # chance level: share of days lying 0-3 days after a neap, from the mean neap spacing over the event record
    nr = neap[(neap >= E.index.min()) & (neap <= E.index.max())]
    chance = 4.0 / np.mean(np.diff(nr).astype("timedelta64[D]").astype(float)) if len(nr) > 2 else np.nan
    # neaps per event, counting only neaps followed by at least 4 of 5 days of valid 300 m density
    okd = D["sig"].notna()
    n_ok = sum(int(okd[t:t + pd.Timedelta(days=4)].sum() >= 4) for t in nr)
    nxt_spring = neap[(neap >= pd.Timestamp("2027-02-01")) & (neap < pd.Timestamp("2027-08-01"))]
    y27 = 2027
    sp27 = sp[sp.index.year == y27]
    last = E.index.max()
    hist_yrs = [y for y in cnt.index if y <= 2025 and cov[y] >= 0.8]
    return dict(ev_n=len(E), ev_first=E.index.min().strftime("%b %Y"), ev_n_spring=int((E["season"] == "spring").sum()),
                ev_frac_neap=f"{100 * frac:.0f}", ev_n_phase=len(ph), ev_spacing=int(np.median(spacing)) if spacing else "—",
                ev_spring_med=f"{np.median(cnt[hist_yrs]):.0f}", ev_spring_min=int(cnt[hist_yrs].min()), ev_spring_max=int(cnt[hist_yrs].max()),
                ev_spring_2010=int(cnt.get(2010, -1)), ev_spring_2016=int(cnt.get(2016, -1)), ev_nyears=len(hist_yrs),
                ev_dO2_med=f"{np.nanmedian(sp['dO2']):.2f}", ev_dO2_2016=f"{dO2.get(2016, np.nan):.2f}",
                ev_last=last.strftime("%d %b %Y"), ev_last_season=E.loc[last, "season"],
                ev_2027_n=len(sp27), ev_2027_list=", ".join(t.strftime("%d %b") for t in sp27.index) or "none yet",
                ev_next_neaps=", ".join(t.strftime("%d %b") for t in nxt[:8]),
                ev_chance=f"{100 * chance:.0f}", ev_neaps_per_event=f"{n_ok / len(E):.0f}" if len(E) else "—",
                ev_neaps_spring27=", ".join(t.strftime("%-d %b") for t in nxt_spring),
                ev_missing_years=", ".join(str(y) for y in range(2009, 2026) if cov[y] < 0.6),
                ev_cov_2010=f"{100 * cov[2010]:.0f}")
