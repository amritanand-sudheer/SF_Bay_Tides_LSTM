"""
Convert the NOAA SF Bay water level file into the NeuralHydrology "generic" dataset format.

Writes one NetCDF per station to data/nh/time_series/, a static attributes table,
the station lists in basins/ and the train/val/test dates in configs/split_dates.yml.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]

# tidal constituent speeds in deg/hour (Schureman 1958)
CONSTITUENTS = {
    # semidiurnal
    "M2": 28.9841042, "S2": 30.0000000, "N2": 28.4397295, "K2": 30.0821373,
    "2N2": 27.8953548, "MU2": 27.9682084, "NU2": 28.5125831, "L2": 29.5284789,
    # diurnal
    "K1": 15.0410686, "O1": 13.9430356, "P1": 14.9589314, "Q1": 13.3986609,
    "J1": 15.5854433, "OO1": 16.1391017,
    # shallow water
    "M3": 43.4761563, "MK3": 44.0251729, "M4": 57.9682084, "MS4": 58.9841042,
    "MN4": 57.4238337, "M6": 86.9523127,
    # long period
    "Mm": 0.5443747, "Mf": 1.0980331, "MSf": 1.0158958, "Sa": 0.0410686, "Ssa": 0.0821373,
}
NODAL_PERIOD_H = 18.613 * 365.2422 * 24.0
T0 = pd.Timestamp("2000-01-01")

STATION_NAMES = {
    "9414290": "San Francisco (Golden Gate)",
    "9414523": "Redwood City",
    "9414750": "Alameda",
    "9414863": "Richmond",
    "9415020": "Point Reyes (open coast)",
    "9415102": "Martinez-Amorco Pier",
    "9415144": "Port Chicago",
}
REF_STATION = "9415020"  # Point Reyes, outside the bay, no gaps
GOLDEN_GATE = (37.8199, -122.4783)

ENV_VARS = ["water_temp", "air_pressure", "air_temp", "wind_u", "wind_v", "wind_gust"]


def astro_features(times):
    t = ((times - T0) / pd.Timedelta(hours=1)).to_numpy(dtype=np.float64)
    cols = {}
    for name, speed in CONSTITUENTS.items():
        phase = np.deg2rad(speed * t)
        cols[f"{name}_sin"] = np.sin(phase)
        cols[f"{name}_cos"] = np.cos(phase)
    # stored but not used as model input (see README)
    nodal = 2 * np.pi * t / NODAL_PERIOD_H
    cols["nodal_sin"] = np.sin(nodal)
    cols["nodal_cos"] = np.cos(nodal)
    return pd.DataFrame(cols, index=times).astype(np.float32)


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.deg2rad, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def split_dates(times, frac_train=0.7, frac_val=0.2):
    # chronological 70/20/10 split on whole days
    days = pd.date_range(times[0].normalize(), times[-1].normalize(), freq="D")
    n = len(days)
    i_tr = int(round(n * frac_train))
    i_va = int(round(n * (frac_train + frac_val)))
    return {
        "train": (days[0], days[i_tr - 1]),
        "validation": (days[i_tr], days[i_va - 1]),
        "test": (days[i_va], days[-1]),
    }


def load_env(env_file, index, stations):
    """Read the weather / water temperature csv and fill the gaps.

    NeuralHydrology drops any sample with a missing input, so the gaps are filled to keep the
    with/without weather runs on the same hours: interpolate gaps up to 6 h, then use the mean of
    the other stations at that hour, then forward fill, then the long-term mean.
    """
    raw = pd.read_csv(env_file, dtype={"station": str}, low_memory=False,
                      usecols=["time", "station", "water_temperature_v", "air_pressure_v",
                               "air_temperature_v", "wind_s", "wind_d", "wind_g"])
    raw["time"] = pd.to_datetime(raw["time"], format="mixed")
    for c in raw.columns[2:]:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")

    # wind speed + direction -> u/v (direction is where the wind comes from)
    d = np.deg2rad(raw["wind_d"])
    raw["wind_u"] = -raw["wind_s"] * np.sin(d)
    raw["wind_v"] = -raw["wind_s"] * np.cos(d)
    raw = raw.rename(columns={"water_temperature_v": "water_temp", "air_pressure_v": "air_pressure",
                              "air_temperature_v": "air_temp", "wind_g": "wind_gust"})

    per = {s: raw[raw.station == s].set_index("time")[ENV_VARS].reindex(index) for s in stations}
    missing = pd.DataFrame({s: per[s].isna().mean() for s in stations}).T

    filled = {}
    for s in stations:
        df = per[s].interpolate(limit=6, limit_area="inside")
        others = pd.concat([per[o] for o in stations if o != s]).groupby(level=0).mean()
        df = df.fillna(others).ffill().fillna(df.mean())
        filled[s] = df.astype(np.float32)
    return filled, missing


def main(raw_file, out_dir, env_file=None):
    ds = xr.open_dataset(raw_file)
    times = pd.DatetimeIndex(ds.time.values)
    assert (np.diff(times[:1000]) == np.timedelta64(1, "h")).all(), "expected hourly data"
    full_index = pd.date_range(times[0], times[-1], freq="h")
    stations = [str(int(s)) for s in ds.station.values]

    astro = astro_features(full_index)
    wl = {s: ds.water_level.sel(station=float(s)).to_series().reindex(full_index).astype(np.float32)
          for s in stations}

    ts_dir = out_dir / "time_series"
    attr_dir = out_dir / "attributes"
    ts_dir.mkdir(parents=True, exist_ok=True)
    attr_dir.mkdir(parents=True, exist_ok=True)

    env = None
    if env_file is not None and Path(env_file).exists():
        env, missing = load_env(env_file, full_index, stations)
        missing.index.name = "station"
        missing.round(4).to_csv(out_dir / "env_missing_fraction.csv")
        print("fraction of weather values missing before filling:")
        print(missing.round(3).to_string())

    for s in stations:
        df = astro.copy()
        df["water_level"] = wl[s]
        df["ref_water_level"] = wl[REF_STATION]
        if env is not None:
            df = df.join(env[s])
        df.index.name = "date"
        out = xr.Dataset.from_dataframe(df)
        out["water_level"].attrs = {"units": "m"}
        out["ref_water_level"].attrs = {"units": "m", "station": REF_STATION}
        out.to_netcdf(ts_dir / f"{s}.nc")

    attrs = pd.DataFrame({
        "gauge_id": stations,
        "lat": [float(ds.lat.sel(station=float(s))) for s in stations],
        "lon": [float(ds.lon.sel(station=float(s))) for s in stations],
    })
    attrs["dist_golden_gate_km"] = haversine_km(GOLDEN_GATE[0], GOLDEN_GATE[1], attrs.lat, attrs.lon)
    attrs["name"] = attrs.gauge_id.map(STATION_NAMES)
    attrs[["gauge_id", "lat", "lon", "dist_golden_gate_km"]].to_csv(attr_dir / "attributes.csv", index=False)
    attrs.to_csv(out_dir / "station_info.csv", index=False)

    # station lists
    basin_dir = ROOT / "basins"
    basin_dir.mkdir(exist_ok=True)
    (basin_dir / "all_stations.txt").write_text("\n".join(stations) + "\n")
    bay = [s for s in stations if s != REF_STATION]
    (basin_dir / "bay_stations.txt").write_text("\n".join(bay) + "\n")
    for held_out in bay:
        (basin_dir / f"loso_train_wo_{held_out}.txt").write_text(
            "\n".join(s for s in bay if s != held_out) + "\n")
        (basin_dir / f"loso_test_{held_out}.txt").write_text(held_out + "\n")

    # NeuralHydrology wants DD/MM/YYYY
    lines = []
    for period, (a, b) in split_dates(full_index).items():
        lines.append(f"{period}_start_date: '{a:%d/%m/%Y}'")
        lines.append(f"{period}_end_date: '{b:%d/%m/%Y}'")
    (ROOT / "configs").mkdir(exist_ok=True)
    (ROOT / "configs" / "split_dates.yml").write_text("\n".join(lines) + "\n")

    print(f"wrote {len(stations)} station files to {ts_dir}")
    print(attrs.to_string(index=False))
    print("\n".join(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, default=ROOT / "data/raw/sf_bay_tides_2013_2026.nc")
    p.add_argument("--out", type=Path, default=ROOT / "data/nh")
    p.add_argument("--env", type=Path, default=ROOT / "data/raw/ECS289_full_env_tides.csv.gz",
                   help="weather csv (.csv or .csv.gz), skipped if the file is missing")
    a = p.parse_args()
    main(a.raw, a.out, a.env)
