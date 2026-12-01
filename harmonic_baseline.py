"""
Harmonic analysis baseline with UTide.

Constituents are fitted on the training period only and then used to predict the whole record.
harmonic_persist24 adds the residual (obs - harmonic) from 24 h earlier, as a simple forecast baseline.
"""
import warnings
from pathlib import Path

import pandas as pd
import utide
import xarray as xr
import yaml

ROOT = Path(__file__).resolve().parents[1]


def train_period():
    s = yaml.safe_load((ROOT / "configs/split_dates.yml").read_text())
    start = pd.to_datetime(s["train_start_date"], format="%d/%m/%Y")
    end = pd.to_datetime(s["train_end_date"], format="%d/%m/%Y") + pd.Timedelta(hours=23)
    return start, end


def main():
    out_dir = ROOT / "results/baselines"
    out_dir.mkdir(parents=True, exist_ok=True)
    info = pd.read_csv(ROOT / "data/nh/station_info.csv", dtype={"gauge_id": str}).set_index("gauge_id")
    t0, t1 = train_period()

    for sid, row in info.iterrows():
        wl = xr.open_dataset(ROOT / f"data/nh/time_series/{sid}.nc")["water_level"].to_series()
        train = wl.loc[t0:t1].dropna()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            coef = utide.solve(train.index.to_numpy(), train.to_numpy(dtype=float), lat=row.lat,
                               method="ols", conf_int="none", trend=False, nodal=True, verbose=False)
            pred = utide.reconstruct(wl.index.to_numpy(), coef, verbose=False).h

        out = pd.DataFrame({"obs": wl.to_numpy(), "harmonic": pred}, index=wl.index)
        out["harmonic_persist24"] = out.harmonic + (out.obs - out.harmonic).shift(24)
        out.index.name = "date"
        out.to_csv(out_dir / f"{sid}.csv", float_format="%.4f")

        const = pd.DataFrame({"constituent": coef.name, "amplitude_m": coef.A, "phase_deg": coef.g})
        const.sort_values("amplitude_m", ascending=False).to_csv(
            out_dir / f"constituents_{sid}.csv", index=False, float_format="%.4f")
        top = const.nlargest(4, "amplitude_m")
        print(sid, row["name"], len(const), "constituents, largest:",
              ", ".join(f"{r.constituent}={r.amplitude_m:.3f}m" for r in top.itertuples()))


if __name__ == "__main__":
    main()
