# Data catalog

Last harvest: 2026-12-24 14:37 UTC by fetch_onc_data.py. ONC data © Ocean Networks Canada (CC-BY 4.0); other sources as credited.

| Path | What | How to read | Files | Latest |
|---|---|---|---|---|
| `radar/<TAG>/YYYY-MM.npz` | ONC HF radar hourly total vectors (.tuv): JFCS Juan de Fuca, SOGCS Strait of Georgia, PRCS Prince Rupert | np.load: times (str yyyymmddTHHMMSS, UTC), lon, lat, u, v (cm/s, east/north). Grid differs month to month: key cells by rounded (lon,lat). | 367 | 2026-12.npz |
| `adcp/<LOC>/YYYY-MM.nc` | ONC ADCP hourly averages: AS04, JF2C (Nortek 2 MHz, NTS), SCVIP, SEVIP (RDI 150 kHz, RADCPTS, 3600 s ensembles) | xarray.open_dataset; u, v (m/s), depth bins, temperature, pressure as delivered by ONC | 325 | 2026-12.nc |
| `scalar/<LOC>_<CAT>/YYYY.csv.gz` | ONC scalar sensors, all properties: CTD, OXYSENSOR at SCVIP, SEVIP, AS04, JF2C (hourly); FGPPN, FGPD, NCBC, BACND, BACAX (daily); Iona WINDMONITOR (hourly); ADCP2MHZ temperature (daily) | pd.read_csv(index_col=0, parse_dates=True); columns 'sensor[unit]'; QC 'clean' (ONC flags applied), UTC | 271 | 2026.csv.gz |
| `fraser/08MF005_daily.csv` | Fraser River at Hope daily discharge 1912-present (status: approved / provisional_supplied / provisional) | pd.read_csv(index_col=0, parse_dates=True); Q m3/s | 1 | 08MF005_daily.csv |
| `sealevel/<STATION>/YYYY.csv.gz` | NOAA CO-OPS hourly water level and tide prediction (MSL, m, UTC): Neah Bay, Port Angeles, Friday Harbor + coastal-trapped-wave chain San Diego to Toke Point | wl_m (verified hourly_height, recent weeks preliminary), pred_m; surge = wl_m - pred_m | 175 | forecast.csv.gz |
| `sealevel/9449880/forecast.csv.gz` | NOAA CO-OPS hourly tide prediction at Friday Harbor (MSL datum, m), 1 Jan this year to 13 months ahead: spring-neap watch windows | pd.read_csv(index_col=0, parse_dates=True); pred_m | 1 | forecast.csv.gz |
| `sealevel_monthly/<STATION>.csv` | NOAA CO-OPS monthly mean sea level since 1980 (MSL datum, m): Neah Bay, Port Angeles, Friday Harbor | columns month, msl_m | 3 | 9449880.csv |
| `ndbc/46087/YYYY.csv.gz` | NDBC buoy 46087 Neah Bay: wind dir/speed/gust, waves, pressure, air/water temperature (UTC) | pd.read_csv(index_col=0, parse_dates=True) | 17 | 2026.csv.gz |
| `ndbc/46041/YYYY.csv.gz` | NDBC buoy 46041 Cape Elizabeth (WA outer coast), from 2015: same columns; used to fill 46087 gaps | pd.read_csv(index_col=0, parse_dates=True) | 12 | 2026.csv.gz |
| `ndbc/46029/YYYY.csv.gz` | NDBC buoy 46029 Columbia River bar, from 2015: same columns; second fill source for 46087 gaps | pd.read_csv(index_col=0, parse_dates=True) | 12 | 2026.csv.gz |
| `wind_sandheads/YYYY.csv.gz` | ECCC Sand Heads (1107010) hourly wind: direction in tens of degrees (from), speed km/h; temp, pressure | pd.read_csv(index_col=0, parse_dates=True) | 19 | 2026.csv.gz |
| `indices/*` | Climate indices as published: ONI, RONI, Nino regions (CPC), PNA, PDO (NCEI ERSSTv5), NPGO, MEI.v2 | raw text; see each provider's format | 8 | pna.monthly.txt |
| `bakun/erdUI486hr.csv` | PFEL Bakun upwelling index 48N 125W, 6-hourly | ERDDAP csv (2nd line = units) | 1 | erdUI486hr.csv |
| `linep/P4_IOS_CTD.csv.gz` | IOS CTD casts at Line P station P4 (48.65N 126.67W), 1972-present | ERDDAP csv (2nd line = units); oxygen DOXYZZ01/DOXMZZ01 mL/L | 1 | P4_IOS_CTD.csv.gz |
| `cproof/*.nc` | C-PROOF Line P glider gridded profiles, 2023-present deployments | xarray.open_dataset; depth x time; T, S, oxygen_concentration (umol/L), potential_density | 8 | dfo-walle652-20261023_grid.nc |

Progress, pending ONC data-product requests and the last run's log are in `manifest.json`.
