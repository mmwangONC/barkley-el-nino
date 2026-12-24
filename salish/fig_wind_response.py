"""Drivers page, Section 5 - how the surface current responds to the wind: an impulse-response and
transfer-function estimate after Fontan & Cornuelle (2015, J. Geophys. Res. Oceans 120, 2945).

Fontan & Cornuelle regressed hourly HF-radar currents (tides removed) on lagged hourly wind, with a taper that
favours recent winds and a regularisation chosen by cross-validation, and Fourier-transformed the impulse
response into a transfer function. Here the same is done for the box-mean surface current of the two ONC
radars: the Fraser-plume box of SOGCS with the Sand Heads wind, and the central Juan de Fuca box of JFCS with
NDBC buoy 46087.

Model (complex notation, c = u + iv in cm/s, w = wind velocity toward which it blows, m/s):
    isotropic     c(t) = sum_k h_k w(t - tau_k)
    anisotropic   c(t) = sum_k [a_k w(t - tau_k) + b_k conj(w(t - tau_k))]
Lags tau_k: hourly to 72 h, then every 3 h to 240 h. Ridge penalty lambda * (1 + tau/48 h) on each coefficient;
lambda chosen by leave-one-year-out cross-validation. Tides: per calendar year, least squares on M2, S2, N2, K2,
K1, O1, P1, Q1. The transfer function H(sigma) = sum_k h_k exp(-2 pi i sigma tau_k) is shown for anticlockwise
(sigma > 0) and clockwise (sigma < 0) frequencies; |H(0)| in (cm/s)/(m/s) is the speed factor in per cent.
Explained variance is the cross-validated R2 of the along- and cross-channel components (305 deg T in the Strait of
Georgia, 288.4 deg T in Juan de Fuca), each year predicted by a fit without that year. Yearly means of current and
wind are removed first, so the estuarine mean flow does not enter the fit.
"""
import os
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import lib, style as S

TIDES = {"M2": 12.4206012, "S2": 12.0, "N2": 12.65834751, "K2": 11.96723606,
         "K1": 23.93447213, "O1": 25.81933871, "P1": 24.06588766, "Q1": 26.868350}   # periods, hours
LAGS = np.r_[np.arange(0, 73), np.arange(75, 241, 3)]
LAMBDAS = [1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6, 3e6, 1e7]


def detide(s):
    out = []
    for y, g in s.groupby(s.index.year):
        ok = g.notna().values
        if ok.sum() < 2000:
            continue
        t = ((g.index - pd.Timestamp("2000-01-01")) / pd.Timedelta(hours=1)).values
        cols = [np.ones(len(t))]
        for P in TIDES.values():
            w = 2 * np.pi / P * t; cols += [np.cos(w), np.sin(w)]
        X = np.column_stack(cols)
        b, *_ = np.linalg.lstsq(X[ok], g.values[ok], rcond=None)
        r = g - X @ b                                          # tides and the annual mean removed
        out.append(r)
    return pd.concat(out) if out else s.iloc[:0]


def wind_uv(spd, dirfrom):
    to = np.radians((dirfrom + 180) % 360)
    return pd.Series(spd * np.sin(to) + 1j * spd * np.cos(to), index=spd.index)


def design(w, aniso):
    """Lagged wind matrix on the hourly index of w (complex)."""
    W = np.column_stack([w.shift(int(k)).values for k in LAGS])
    return np.hstack([W, np.conj(W)]) if aniso else W


def fit_site(c, w, aniso, axis_deg):
    """c, w: hourly complex series on the same index. Returns coefficients, CV R2 (along, cross), lambda."""
    X = design(w, aniso)
    y = c.values
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    years = c.index.year.values
    yrs = [y_ for y_ in np.unique(years[ok]) if (ok & (years == y_)).sum() > 2000]
    pen = np.tile(1 + LAGS / 48.0, 2 if aniso else 1)
    N = {}
    for y_ in yrs:
        m = ok & (years == y_)
        Xm = X[m]; N[y_] = (Xm.conj().T @ Xm, Xm.conj().T @ y[m], m)
    best = None
    for lam in LAMBDAS:
        pred = np.full(len(y), np.nan, complex)
        for y_ in yrs:
            A = sum(N[k][0] for k in yrs if k != y_); b = sum(N[k][1] for k in yrs if k != y_)
            h = np.linalg.solve(A + lam * np.diag(pen), b)
            m = N[y_][2]; pred[m] = X[m] @ h
        mm = np.isfinite(pred)
        rot = np.exp(-1j * np.radians(90 - axis_deg))                  # along-channel -> real part
        ya, pa = y[mm] * rot, pred[mm] * rot
        ru = 1 - np.var(ya.real - pa.real) / np.var(ya.real)
        rv = 1 - np.var(ya.imag - pa.imag) / np.var(ya.imag)
        if best is None or ru + rv > best[1] + best[2]:
            best = (lam, ru, rv)
    lam = best[0]
    A = sum(N[k][0] for k in yrs); b = sum(N[k][1] for k in yrs)
    h = np.linalg.solve(A + lam * np.diag(pen), b)
    return h, best[1], best[2], lam, len(yrs), int(ok.sum())


def transfer(h, sig_cpd):
    tau_d = LAGS / 24.0
    return np.array([np.sum(h[:len(LAGS)] * np.exp(-2j * np.pi * s * tau_d)) for s in sig_cpd])


def inertial_decay(h, f_cpd):
    """e-folding time (days) of the clockwise near-inertial part of the impulse response, 12-120 h."""
    tau_d = LAGS / 24.0
    m = (LAGS >= 12) & (LAGS <= 120)
    # band-limited part: project the impulse response on clockwise rotation at -f, smooth over one inertial period
    z = h[:len(LAGS)] * np.exp(-2j * np.pi * f_cpd * tau_d)          # CW rotation at -f becomes slow
    zs = pd.Series(z).rolling(9, center=True, min_periods=3).mean().values
    a = np.abs(zs[m]); t = tau_d[m]
    ok = a > 0
    if ok.sum() < 10:
        return np.nan
    p = np.polyfit(t[ok], np.log(a[ok]), 1)
    T = -1 / p[0] if p[0] < 0 else np.nan
    return T if T <= 10 else np.nan                                   # longer: no resolved inertial response


def sites():
    sog = lib.sog_outflow_hourly(); jdf = lib.jdf_outflow_hourly()
    sh = lib.sandheads_wind()
    nb = lib.ndbc("46087")[["WSPD", "WDIR"]].resample("h").mean()
    return [("SOGCS", "Strait of Georgia, Fraser-plume box (SOGCS), Sand Heads wind", sog, sh, 49.11, lib.SOG_AXIS),
            ("JFCS", "Juan de Fuca, central box (JFCS), NDBC 46087 wind", jdf, nb, 48.25, lib.JDF_AXIS)]


def build(figdir):
    out = {}
    fig, ax = plt.subplots(2, 2, figsize=(12, 7.6))
    sig = np.linspace(-3, 3, 601)
    for r, (tag, label, cur, wnd, lat, axis) in enumerate(sites()):
        key = "wr_" + tag[:3].lower()
        c = (detide(cur["u"]) + 1j * detide(cur["v"])).rename("c")
        w = wind_uv(wnd["WSPD"], wnd["WDIR"]).interpolate(limit=3)
        w = w - w.groupby(w.index.year).transform("mean")                 # yearly mean wind removed, as for the current
        idx = c.index.intersection(w.index)
        c, w = c.reindex(idx), w.reindex(idx)
        f_cpd = 2 * 7.2921e-5 * np.sin(np.radians(lat)) * 86400 / (2 * np.pi)
        res = {}
        for aniso in (False, True):
            h, ru, rv, lam, ny, nh = fit_site(c, w, aniso, axis)
            res[aniso] = (h, ru, rv, lam)
        h_iso = res[False][0]
        H = transfer(h_iso, sig)
        H0 = transfer(h_iso, [0.0])[0]
        Hf = transfer(h_iso, [-f_cpd])[0]
        T_in = inertial_decay(h_iso, f_cpd)
        a = ax[r, 0]
        a.plot(sig, np.abs(H), color="#2166ac", lw=1.2, label="isotropic")
        if True:
            ha, hb = res[True][0][:len(LAGS)], res[True][0][len(LAGS):]
            Ha = transfer(ha, sig); Hb = transfer(hb, -sig)
            a.plot(sig, np.abs(Ha), color="#b2182b", lw=0.8, ls="--", label="anisotropic, co-rotating part")
        for x_ in (-f_cpd, f_cpd):
            a.axvline(x_, color="0.5", lw=0.6, ls=":")
        a.text(-f_cpd, a.get_ylim()[1] * 0.95, " −f", fontsize=8, va="top"); a.text(f_cpd, a.get_ylim()[1] * 0.95, " +f", fontsize=8, va="top")
        a.set_xlabel("frequency (cycles/day; negative = clockwise)"); a.set_ylabel("|H|  (cm/s per m/s)")
        a.set_title(f"({'ac'[r]}) {label}\nCV R² along/cross: isotropic {100*res[False][1]:.0f}/{100*res[False][2]:.0f} %, anisotropic {100*res[True][1]:.0f}/{100*res[True][2]:.0f} %", fontsize=9, loc="left"); a.legend(fontsize=7)
        a2 = ax[r, 1]
        a2.plot(LAGS / 24, np.abs(h_iso), color="#2166ac", lw=1)
        a2.set_xlabel("lag (days)"); a2.set_ylabel("|h|  (cm/s per m/s per hour)")
        a2.set_title(f"({'bd'[r]}) impulse response; near-inertial e-folding {T_in:.1f} d" if np.isfinite(T_in) else f"({'bd'[r]}) impulse response",
                     fontsize=9, loc="left")
        out.update({f"{key}_r2a_iso": int(round(100 * res[False][1])), f"{key}_r2c_iso": int(round(100 * res[False][2])),
                    f"{key}_r2a_aniso": int(round(100 * res[True][1])), f"{key}_r2c_aniso": int(round(100 * res[True][2])),
                    f"{key}_speed": round(float(abs(H0)), 2), f"{key}_angle": int(round(float(np.degrees(np.angle(H0))))),
                    f"{key}_Hf": round(float(abs(Hf)), 2), f"{key}_Tin": round(float(T_in), 1) if np.isfinite(T_in) else None,
                    f"{key}_nyears": res[False] and int(len(np.unique(c.dropna().index.year))),
                    f"{key}_lambda": res[False][3], f"{key}_fcpd": round(float(f_cpd), 2),
                    f"{key}_years": f"{c.dropna().index.year.min()}–{c.dropna().index.year.max()}"})
    fig.suptitle("Response of the surface current to the wind (impulse response and transfer function, after Fontan & Cornuelle 2015)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "fig_wind_response.png"), dpi=150)
    plt.close(fig)
    lib.save_metrics("drivers", out)
    return out
