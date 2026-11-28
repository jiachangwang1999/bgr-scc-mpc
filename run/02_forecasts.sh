#!/usr/bin/env bash
# Forecast and evapotranspiration inputs, then the pairing with observations.
#
#   download_tigge.py       TIGGE control forecast -> data/tigge_grib/
#   extract_city_series.py  GRIB -> daily lead-time series at the city point
#   extract_et.py           REA monthly means -> monthly ET climatology
#   build_pairs.py          forecast series joined with the GSOD observation
set -euo pipefail
source "$(dirname "$0")/00_env.sh"

run data_prep/download_tigge.py
run data_prep/extract_city_series.py
run data_prep/extract_et.py
run data_prep/build_pairs.py
