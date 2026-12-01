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

## Experiments

| name | inputs | question |
|---|---|---|
| Harmonic (UTide) | 68 constituents fitted on the train period | classical tide prediction |
| `exp1_astro` | astronomical inputs + station attributes + station one-hot | can an LSTM reproduce tide prediction? |
| Harmonic + persist24 | harmonic + residual from 24 h earlier | simple 24 h forecast |
| `exp2_astro_lag24` | exp1 + the station's water level from 24 h earlier | can it learn the non-tidal part (24 h forecast)? |
| `exp1_astro_env` | exp1 + weather at the same hour | does weather help? |
| `exp2_astro_lag24_env` | exp2 + weather from 24 h earlier | does weather help the forecast? |
| `exp3_loso_<id>` | astronomical inputs + Point Reyes water level + lat/lon/distance, trained on 5 bay stations | can it predict a station it never saw? |

All models use NeuralHydrology's `cudalstm`: 64 hidden units, 168 h input window (72 h for exp 3), MSE loss, Adam,
output dropout 0.4, 8 epochs. We validate every epoch and test the epoch with the lowest validation loss
(saved in `runs/<run>/best_epoch.txt`).

The 18.6-year nodal cycle is stored in the data files but not used as an input. In an earlier version it was, and the
model overfit badly (train RMSE ~4 cm while validation RMSE went up from 19 to 23 cm). The training period only covers
about half a nodal cycle, so the model could use it as a calendar and memorise past weather.

## Results (test period, mean over stations)

| method | RMSE (cm) | NSE | HW/LW timing error (min) |
|---|---|---|---|
| Harmonic (UTide) | 11.4 | 0.96 | 6.6 |
| LSTM astro | 15.9 | 0.92 | 12.8 |
| Harmonic + persist24 | 4.9 | 0.99 | 7.5 |
| LSTM astro + lag24 | 6.0 | 0.99 | 5.9 |

With vs without weather:

| | without | with | storm hours without | storm hours with |
|---|---|---|---|---|
| Exp 1 RMSE (cm) | 15.9 | 13.4 | 30.3 | 21.9 |
| Exp 2 RMSE (cm) | 6.05 | 5.69 | 13.3 | 10.7 |

Weather lowers the error at every station, mostly during storms, but the LSTMs are still behind the
harmonic based methods. The unseen-station models beat a harmonic fit at 4 of 6 stations (Alameda 6.7 vs 10.9 cm)
but do worse at Port Chicago and Redwood City. Full tables are in `results/summary.md`.

Integrated Gradients (`results/attributions/`): the tidal inputs carry most of the attribution at every station,
air pressure is the most important weather variable, and the weather share is highest at Port Chicago and Martinez
and goes up during storm hours.

These are single runs (one seed), so small differences between stations should not be over-interpreted.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./run_all.sh
```

Use `DEVICE=cpu ./run_all.sh` or `DEVICE=cuda:0 ./run_all.sh` if you are not on an Apple Silicon Mac.

The trained weights (best epoch only) are in `runs/`, so `run_all.sh` does not retrain; it only runs the test
evaluation and rebuilds the results. Delete a run folder to retrain that model.

Integrated Gradients (~15 min on an M-series Mac):

```bash
python src/attributions.py --device mps --steps 256
```

## Files

```
src/prepare_data.py       raw data -> NeuralHydrology generic dataset, station lists, split dates
src/make_configs.py       writes the experiment configs in configs/
src/harmonic_baseline.py  UTide baseline
src/evaluate.py           metrics, figures, results/summary.md
src/attributions.py       Integrated Gradients
run_all.sh                full pipeline
configs/                  NeuralHydrology configs
basins/                   station lists
runs/                     trained models (config, scaler, best-epoch weights, training log)
results/                  metrics csvs, figures, summary.md, test_period_predictions.csv
results/attributions/     Integrated Gradients results
```

Metrics: RMSE, NSE, Pearson r, KGE, percent bias, and the timing and height error of high and low water.
