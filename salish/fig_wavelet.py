"""Live wavelet coherence between the Strait of Georgia plume-box surface current and its drivers.

Daily subtidal along-strait (305 T) current in the SOGCS plume box against (a) local wind stress at Sand Heads along 305 T,
(b) outer-coast (remote) wind stress at NDBC 46087 along 340 T and (c) Fraser discharge at Hope. Morlet wavelet coherence
(pycwt; Grinsted et al. 2004), 95 % significance against AR1 red noise by Monte Carlo. Gaps of up to 10 days are interpolated;
longer gaps are shaded grey and their coherence is not shown.
"""
import os
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import lib, style as S

MAXGAP = 14     # gaps up to this many days are interpolated (the one SOGCS radar gap since 2020 is 11 days, 4-14 Jul 2022)
MARK = 5        # interpolated stretches longer than this are hatched and left out of the summary numbers


def _prep(s, idx):
    s = s.reindex(idx).astype(float)
    gap = s.isna()
    run = (gap != gap.shift()).cumsum()
    size = gap.groupby(run).transform("size")
    long_gap = gap & size.gt(MAXGAP)
    interp = gap & size.gt(MARK) & ~long_gap
    f = s.interpolate(limit_area="inside").fillna(s.mean())
    return (f - f.mean()) / f.std(), long_gap, interp


SIGFILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "wct_sig.npz")


def _significance(pycwt, x, y, dt, mother, key, nf, mc=60):
    """95 % coherence level against AR1 red noise (Monte Carlo, as in Grinsted et al. 2004). The Monte Carlo is slow,
    so the levels are stored in static/wct_sig.npz with the AR1 coefficients they were computed for, and reused
    while the coefficients of the current series stay within 0.02 of them."""
    def _ar1(v):
        # pycwt.ar1 raises a bare Warning for very persistent series (the Fraser): fall back to the
        # sample lag-1 autocorrelation, capped below 1
        try:
            return float(pycwt.ar1(v)[0])
        except Warning:
            v = np.asarray(v, float) - np.nanmean(v)
            return float(min(np.corrcoef(v[:-1], v[1:])[0, 1], 0.995))
    a1 = _ar1(x); a2 = _ar1(y)
    store = dict(np.load(SIGFILE, allow_pickle=True)) if os.path.exists(SIGFILE) else {}
    k = key.replace(" ", "_").replace("(", "").replace(")", "")
    if f"{k}_sig" in store:
        b1, b2 = store[f"{k}_ar1"]
        if abs(a1 - b1) < 0.02 and abs(a2 - b2) < 0.02 and len(store[f"{k}_sig"]) == nf:
            return store[f"{k}_sig"]
    sig = pycwt.wct_significance(a1, a2, dt=dt, dj=1 / 8, s0=2 * dt, J=nf - 1, significance_level=0.95,
                                 wavelet=mother, mc_count=mc, progress=False, cache=False)
    store[f"{k}_sig"] = sig; store[f"{k}_ar1"] = np.array([a1, a2])
    try:
        np.savez(SIGFILE, **store)
    except OSError:
        pass
    return sig


def build(figdir):
    import pycwt
    import fig_drivers as Dm
    y0 = 2020
    cur = lib.subtidal_daily(lib.sog_outflow_hourly()["along"]) if hasattr(lib, "sog_outflow_hourly") else None
    if cur is None:
        h = lib.radar_box_hourly("SOGCS", box=lib.SOG_BOX, axis=lib.SOG_AXIS, min_cells=20, name="SOGCS_box")
        cur = lib.subtidal_daily(h["along"])
    cur = cur[f"{y0}":]
    drv = Dm.drivers(lib.SOG_AXIS, "sandheads")
    rem, src, fits = lib.remote_wind_filled(340.0)
    drv["remote wind (46087)"] = rem
    names = [("local wind", "Local wind stress (Sand Heads, along 305°T)"),
             ("remote wind (46087)", "Outer-coast wind stress (NDBC 46087 + fill, along 340°T)"),
             ("Fraser", "Fraser discharge (Hope)")]
    idx = pd.date_range(cur.dropna().index.min(), cur.dropna().index.max(), freq="D")
    x, gx, ix = _prep(cur, idx)
    dt = 1.0
    mother = pycwt.Morlet(6)
    fig, axs = plt.subplots(3, 1, figsize=(7.2, 7.6), sharex=True, gridspec_kw=dict(hspace=0.35))
    M = {}
    for ax, (k, ttl) in zip(axs, names):
        y, gy, iy = _prep(drv[k], idx)
        WCT, aWCT, coi, freq, _ = pycwt.wct(x.values, y.values, dt, dj=1 / 8, s0=2 * dt, J=-1, sig=False,
                                            wavelet=mother, normalize=True)
        sig = _significance(pycwt, x.values, y.values, dt, mother, k, len(freq))
        per = 1 / freq
        keep = per <= 400
        W = np.ma.masked_invalid(WCT[keep]); P = per[keep]
        bad = (gx | gy).values
        W[:, bad] = np.ma.masked
        t = mdates.date2num(idx.to_pydatetime())
        pc = ax.pcolormesh(t, P, W, cmap="magma", vmin=0, vmax=1, shading="auto")
        sg = sig[keep] if sig is not None else None
        if sg is not None:
            ax.contour(t, P, WCT[keep] / sg[:, None] if sg.ndim == 1 else WCT[keep] / sg, [1], colors="w", linewidths=0.7)
        ax.fill_between(t, coi, P.max(), color="w", alpha=0.45, lw=0)
        bt = np.where(bad)[0]
        if len(bt):
            for g in np.split(bt, np.where(np.diff(bt) > 1)[0] + 1):
                ax.axvspan(t[g[0]], t[g[-1]], color="#bdbdbd", zorder=3)
        # interpolated stretches (>5 days): hatched, excluded from the summary numbers
        it = np.where((ix | iy).values)[0]
        if len(it):
            for g in np.split(it, np.where(np.diff(it) > 1)[0] + 1):
                ax.axvspan(t[g[0]], t[g[-1]] + 1, facecolor="none", edgecolor="#bdbdbd", hatch="////", lw=0, zorder=3)
        # days whose outer-coast wind came from a substitute buoy: coloured strip along the top of the panel
        if k.startswith("remote"):
            sub = src.reindex(idx).fillna("")
            for st, colr in (("46041", "#41ab5d"), ("46029", "#9ecae1")):
                ft = np.where((sub == st).values)[0]
                if len(ft):
                    for g in np.split(ft, np.where(np.diff(ft) > 1)[0] + 1):
                        if len(g) >= 3:
                            ax.axvspan(t[g[0]], t[g[-1]] + 1, ymin=0.93, ymax=1.0, color=colr, lw=0, zorder=4, clip_on=False)
        for pp, lab in [(6, "2–10 d (weather)"), (14.8, "spring–neap"), (365, "annual")]:
            ax.axhline(pp, color="#9ecae1", lw=0.6, ls=":")
            ax.text(t[-1], pp, " " + lab, fontsize=6, color="#6baed6", va="center")
        ax.set_yscale("log"); ax.set_ylim(P.max(), P.min()); ax.set_ylabel("Period (days)", fontsize=7.5)
        ax.set_title(f"Plume-box current vs {ttl}", fontsize=8.5, loc="left"); ax.tick_params(labelsize=7)
        # time-mean coherence in the weather band, outside gaps and the cone of influence
        band = (P >= 2) & (P <= 10)
        inside = (~(bad | (ix | iy).values))[None, :] & (P[:, None] < coi[None, :])
        vals = np.asarray(WCT[keep])[band][inside[band]]
        sigf = (np.asarray(WCT[keep]) > (sg[:, None] if sg.ndim == 1 else sg))[band][inside[band]] if sg is not None else np.array([])
        key = k.split()[0]
        M[f"wc_{key}_mean"] = f"{np.nanmean(vals):.2f}" if vals.size else "—"
        M[f"wc_{key}_sigfrac"] = f"{100 * np.nanmean(sigf):.0f}" if sigf.size else "—"
    axs[-1].xaxis_date(); axs[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    cb = fig.colorbar(pc, ax=axs, fraction=0.025, pad=0.1); cb.set_label("Wavelet coherence", fontsize=7.5)
    S.letter(axs[0], "a"); S.letter(axs[1], "b"); S.letter(axs[2], "c")
    S.save(fig, os.path.join(figdir, "fig_wavelet.png"))
    M.update(wc_start=idx[0].strftime("%b %Y"), wc_end=idx[-1].strftime("%d %b %Y"))
    sub = src.reindex(idx).fillna("")
    for st, f in fits.items():
        M[f"wc_fill_{st}_r"] = f"{f['r']:.2f}"; M[f"wc_fill_{st}_n"] = f["n"]
        M[f"wc_fill_{st}_days"] = int((sub == st).sum())
    return M
