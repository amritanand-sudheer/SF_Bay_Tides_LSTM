# Predicting SF Bay tides with an LSTM

ECS 289G final project, Group 1

**Research question:** Can high-frequency water level observations across the San Francisco Bay be used with an LSTM
to predict localized tidal fluctuation?

We train LSTMs with [NeuralHydrology](https://github.com/neuralhydrology/neuralhydrology) on hourly NOAA water levels
from 7 stations (Jan 2013 to Oct 2026) and compare them with harmonic analysis (UTide), the standard method behind
tide tables. We also test whether weather and water temperature help, whether the model can predict a station it
was never trained on, and which inputs the model relies on (Integrated Gradients).

## Data

| file | contents |
|---|---|
| `data/raw/sf_bay_tides_2013_2026.nc` | hourly water level (m, MLLW) for 7 NOAA stations |
| `data/raw/ECS289_full_env_tides.csv.gz` | water temperature, air pressure, air temperature, wind speed/direction/gust for the same stations |

Stations: San Francisco 9414290, Redwood City 9414523, Alameda 9414750, Richmond 9414863,
Point Reyes 9415020 (open coast), Martinez 9415102, Port Chicago 9415144.

NeuralHydrology has no tide dataset, so `src/prepare_data.py` converts the data to its `generic` format
(one NetCDF per station with a `date` coordinate, plus `attributes/attributes.csv`). Each station file has:

- `water_level` – the target
- 50 astronomical inputs: sin and cos of the phase of 25 tidal constituents (M2, S2, N2, K2, 2N2, MU2, NU2, L2,
  K1, O1, P1, Q1, J1, OO1, M3, MK3, M4, MS4, MN4, M6, Mm, Mf, MSf, Sa, Ssa), computed from the time only, so they are
  known for any future date
- `ref_water_level` – Point Reyes water level (used in experiment 3)
- the 6 weather variables (wind converted to u/v). Gaps are filled: interpolation up to 6 h, then the mean of the
  other stations, then forward fill. `data/nh/env_missing_fraction.csv` lists how much was missing.

Static attributes: lat, lon and distance from the Golden Gate.

Split (chronological 70/20/10):

| period | dates |
|---|---|
| train | 01/01/2013 – 06/09/2022 |
| validation | 07/09/2022 – 13/06/2025 |
| test | 14/06/2025 – 31/10/2026 |
