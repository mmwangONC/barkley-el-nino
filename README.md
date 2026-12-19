# Salish Sea and Vancouver Island ocean observations: open data, live analyses

**Website: https://mmwangonc.github.io/barkley-el-nino/salish/**

This repository builds a public website from open ocean observations in the Salish Sea and off the west coast of Vancouver Island. Most of the data come from
[Ocean Networks Canada](https://www.oceannetworks.ca) (ONC): cabled and moored instruments from the Strait of Georgia to Barkley Canyon, and three HF-radar
networks. The rest are public NOAA, ECCC, DFO and C-PROOF records. The data are downloaded twice a week (Mondays and Thursdays) and every figure and
number on the site is then recomputed.

## Where to start

| Page | What it is |
|---|---|
| [Science highlights](https://mmwangonc.github.io/barkley-el-nino/salish/science.html) | Eight results, one figure each, including how the 2026–27 El Niño reached this coast. Free to reuse with credit. |
| [Ocean report](https://mmwangonc.github.io/barkley-el-nino/salish/bulletin.html) | Current conditions against earlier years, updated twice a week, and what we are watching in 2027. |
| [Data for users](https://mmwangonc.github.io/barkley-el-nino/salish/data.html) | Every ONC record in the region with its length and gaps, and how to load it in three lines of code. |
| [Open questions](https://mmwangonc.github.io/barkley-el-nino/salish/open.html) | Studies these records could support. |
| [From the literature](https://mmwangonc.github.io/barkley-el-nino/salish/learning.html) | Papers read, and the methods borrowed from them for ONC data. |

## Using the data

The files behind the site are on the [`data` branch](https://github.com/mmwangONC/barkley-el-nino/tree/data) and can be read directly, for example:

```python
import pandas as pd
url = "https://raw.githubusercontent.com/mmwangONC/barkley-el-nino/data/scalar/SCVIP_CTD/2026.csv.gz"
ctd = pd.read_csv(url, index_col=0, parse_dates=True)   # hourly, UTC
```

`DATA_CATALOG.md` on that branch lists every file and variable. The full-resolution archive, with ONC's quality flags, is available through
[Oceans 3.0](https://data.oceannetworks.ca).

ONC data are © Ocean Networks Canada and licensed CC-BY 4.0. Please cite the dataset DOI given for each instrument in Oceans 3.0 and acknowledge Ocean
Networks Canada. Other sources keep their own terms (see the Data for users page).

## Questions and ideas

Planning a study with these records, found a problem, or have an idea? Please [open an issue](https://github.com/mmwangONC/barkley-el-nino/issues).
Scientific contact: Manman Wang, HF radar and physical oceanography, Ocean Networks Canada ([manmanw@uvic.ca](mailto:manmanw@uvic.ca)).

## How it is built

| Path | What it does |
|---|---|
| `fetch_onc_data.py` | Downloads ONC and public data onto the `data` branch (GitHub Actions workflow `fetch-onc-data`, Mondays and Thursdays). |
| `salish/` | Analysis and figure code (`fig_*.py`), page sources (`pages/`), news and literature tables (`news/`) and the site builder (`build_site.py`). |
| `generate_site.py`, `barkley/` | The Barkley Slope El Niño page at the site root (workflow `weekly-update`, Mondays) and its static inputs. |
| `docs/` | The built website, served by GitHub Pages. |

To build the site locally: `SALISH_DATA=<path to a checkout of the data branch> python salish/build_site.py`.

## Licence

Code: MIT (see `LICENSE`). Data: as licensed by each provider; ONC data CC-BY 4.0.
