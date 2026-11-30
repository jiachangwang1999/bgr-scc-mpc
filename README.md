# Calibrated rainfall forecasts and model predictive control for blue-green roofs

Code for the paper. It covers the whole chain: downloading and pairing the
observations and forecasts, calibrating the rainfall forecast, running the
blue-green roof (BGR) model under model predictive control (MPC), and drawing
the results figures.

Rainfall data are public (NOAA GSOD, ECMWF TIGGE, Zenodo), so no data are
redistributed here. Only the code and the small station table are included.

---

## 1. Layout

```
data_prep/     raw data download, station selection, pairing with observations
scc/           seasonally coherent calibration (SCC) of the rainfall forecast
mpc/           BGR water balance, dynamic program, experiment driver
figures/       the scripts that produce the results figures (4-9)
run/           shell drivers that call the above in order
data/          created at run time, not tracked
```

## 2. Requirements

Python 3.11 or newer.

```bash
pip install -r requirements.txt
```

The GRIB reader needs the ecCodes C library. Install it with conda
(`conda install -c conda-forge eccodes`) or a system package (`apt install
libeccodes-dev`, `brew install eccodes`) before `pip install eccodes`.

## 3. Data sources

| Input | Source | Where the code expects it |
| --- | --- | --- |
| Daily rainfall observations | NOAA NCEI, Global Summary of the Day, `https://www.ncei.noaa.gov/data/global-summary-of-the-day/access` | `data/gsod_downloads/<year>/<station>.csv`, built by `data_prep/download_gsod.py` |
| Deterministic rainfall forecast | ECMWF TIGGE control forecast, total precipitation, via the Copernicus CDS dataset `tigge-forecasts` (origin `ecmwf`, `forecast_type=control_forecast`) | `data/tigge_grib/<city>/tigge_cf_<year>.grib`, built by `data_prep/download_tigge.py` |
| Reference evapotranspiration | Monthly evaporation fields (`E`) of the REA dataset, Zenodo `10.5281/zenodo.4595941`, one file per year named `REA_<year>_mon.nc` | `data/et_raw/` |
| Koppen-Geiger climate zones | Beck et al. (2018) maps, 1991-2020, 0.01 deg | `data/koppen_geiger_0p01.tif` (optional, city screening only) |
| Urban population | GHS-UCDB R2024A, European Commission JRC | `data/GHS_UCDB_GLOBE_R2024A_V1_2/GHS_UCDB_GLOBE_R2024A.gpkg` (optional, city screening only) |

The last two optional entries are only needed if the city set is changed;
`data_prep/merge_ucdb.py` and `data_prep/add_koppen.py` screen candidate cities
by population and climate zone.

The eight cities and their stations are listed in
`data_prep/tables/city_station_map.csv`: one GSOD station per city, chosen as the
closest station with a complete record.

Periods, fixed throughout:

| Stage | Window |
| --- | --- |
| Observed climatology and transform fit | 2001-01-01 to 2017-12-31 |
| SCC training | 2018-01-01 to 2020-12-31 |
| Evaluation | 2021-01-01 to 2024-12-21 |

Days without a valid record are discarded.

## 4. Running the chain

Every script reads the data root from `MPC_DATA_DIR` and defaults to `./data`.
CDS credentials are read from `CDS_API_KEY`:

```bash
export MPC_DATA_DIR=$PWD/data
export CDS_API_KEY=<your key>
```

```bash
bash run/01_observations.sh     # station table -> GSOD -> merged daily series
bash run/02_forecasts.sh        # TIGGE download -> city series -> pair with observations
bash run/03_scc.sh              # transform, climatology, SCC fit, calibration
bash run/04_mpc.sh              # paper configuration plus the three scans
bash run/05_figures.sh          # figures 4-9
```

`run/run_all.sh` calls all five in order. Each stage is resumable: downloads skip
files that already exist, and the MPC driver writes one directory per
configuration.

## 5. Figures

This package reproduces the results figures only, i.e. figures 4-9.

| Figure | Produced by | Reads |
| --- | --- | --- |
| 4, two regimes | `figures/fig04_two_regimes.py` | `data/mpc_results_paper/`, `data/tigge_cities/` |
| 5, cost vs lead time | `figures/prepare_lead_scan.py`, then `figures/fig05_cost_vs_lead.py` | `data/mpc_results_h1` ... `h10` |
| 6, CRPS | `figures/prepare_crps.py`, then `figures/fig06_crps.py` | `data/scc/calibrated*/`, `data/tigge_cities/` |
| 7, cost reduction | `figures/fig07_reduction.py` | `data/mpc_results_paper/summary.csv` |
| 8, cost vs storage | `figures/fig08_cost_vs_capacity.py` | `data/mpc_results_ss*/`, `data/mpc_results_paper/` |
| 9, alpha-beta scan | `figures/prepare_ab_scan.py`, then `figures/fig09_alpha_beta.py` | `data/mpc_results_ab_*/` |

Figures are written to `figures_out/`, which each script creates if it does not
exist. Figure 1 was drawn by hand; figures 2 and
3 were assembled in a vector editor; the six results figures are written
directly.

## 6. Model settings and arms

All model parameters live in `mpc/mpc_config.py`. The figure scripts repeat a few
display constants of their own (the storage capacity used for a reference line,
city latitudes, arm colours); these are used for drawing only and affect no
model result. The paper configuration is the default in `mpc_config.py`:

| Setting | Value |
| --- | --- |
| Forecast horizon | `LEAD_DAYS = 11`, i.e. today plus 10 forecast days |
| Storage capacity `S_s_max` | 200 mm, 801 state grid points |
| Supply `G_max` | 0 mm/day (release only, no controlled supply) |
| Release `W_max` | 200 mm/day, 10 mm grid step |
| Overflow penalty `alpha` | 1 |
| Irrigation price multiplier `beta` | 1 (`P_irr = beta * P_max`) |
| Price | constant, `A = 0`, `B = 1` |
| Terminal water value | `ramp` |
| Tie-break | `minpos` |

Five arms per city, ordered by how much forecast information they use:

| Arm | Paper name | Forecast input |
| --- | --- | --- |
| `S0` | NC (no control) | none, the roof is left untouched |
| `S1` | RAW | raw deterministic forecast |
| `S2` | SCC-MEAN | conditional mean `E[o\|f]` |
| `S3` | SCC-DIS | calibrated 50-member ensemble |
| `S4` | PF | perfect forecast, upper bound |

`mpc/run_mpc.py` is the only entry point. It patches `mpc_config` before the
downstream modules import it and then asserts that the overrides arrived:

```bash
python mpc/run_mpc.py                                  # paper configuration
python mpc/run_mpc.py --dry                            # print the config and exit
python mpc/run_mpc.py --lead 7 --out h6                # horizon scan
python mpc/run_mpc.py --ss 160 --out ss160             # capacity scan
python mpc/run_mpc.py --alpha 3 --out ab_a3b1          # alpha-beta scan
python mpc/run_mpc.py --cities Chicago --arms S1,S3    # a subset
```

Results go to `data/mpc_results_<suffix>/`: one CSV per city and arm, plus
`summary.csv` with one row per city and arm. A subset run writes the same
`summary.csv`, so give it its own `--out` suffix when you do not mean to replace
the full run.

## 7. Environment variables

| Variable | Default | Meaning |
| --- | --- | --- |
| `MPC_DATA_DIR` | `./data` | data root |
| `CDS_API_KEY`, `CDS_API_URL` | -, `https://ecds.ecmwf.int/api` | CDS credentials |
| `SCC_ROOT` | `<data>/scc` | SCC outputs |
| `PAIR_ROOT` | `<data>` | directory holding `tigge_cities/` and `paired_fc/` |
| `TIGGE_DIR_ENV` | `<data>/tigge_cities` | forecast series read by the MPC |
| `MPC_RESULTS_DIR` | `<data>/mpc_results_paper` | results read by the figure scripts |
| `MPC_OUT_SUBDIR` | `paper` | suffix of the output directory |
| `MPC_LEAD_DAYS` | 11 | horizon of the MPC |
| `SCC_LEADS` | 1-10 | lead times of the calibration |
| `SCC_CITIES` | the eight cities | subset used by the SCC steps |
| `SCC_TRANSFORM` | `power` | transform family (`power` or `logsinh`) |
| `SCC_S2_SUBDIR` / `MPC_S2_SUBDIR` | `calibrated_s2mean` | conditional-mean series |
| `MPC_EVAL_END` | `2024-12-21` | last evaluated day |
| `LU_ET_DIR` | `<data>/et_raw` | REA monthly files |
| `STATION_MAP` | `data_prep/tables/city_station_map.csv` | city to station table |
| `KOPPEN_TIF` | see section 3 | Koppen-Geiger GeoTIFF |

## 8. Notes

- The cost is a water-volume equivalent, `C = alpha * O + beta * I_r`, in
  millimetres; `I_r` is the water bought when the store is empty. It is not an
  engineering cost.
- `MPC_MODE = "dp"` uses backward dynamic programming over the 801-point state
  grid. The enumeration fallback is not used in the paper.
- The evaluation keeps days with a complete observation record; the number of
  dropped days per city is written to `data/mpc_results_*/dropped_days.csv`.
