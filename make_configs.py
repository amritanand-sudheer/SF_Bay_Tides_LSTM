"""
Write the NeuralHydrology config files for all experiments.

exp1_astro            tide prediction from the astronomical inputs only
exp2_astro_lag24      24 h ahead forecast, adds the station's water level from 24 h earlier
exp1_astro_env        exp1 + weather / water temperature at the same hour
exp2_astro_lag24_env  exp2 + weather / water temperature from 24 h earlier
exp3_loso_<id>        leave-one-station-out: train on 5 bay stations, test on the one left out
"""
import argparse
from pathlib import Path

import yaml

from prepare_data import CONSTITUENTS, ENV_VARS

ROOT = Path(__file__).resolve().parents[1]

# nodal_sin/cos are left out on purpose: the training period only covers half a nodal cycle
# and the model ended up using them as a calendar (overfitting), see README
ASTRO = [f"{c}_{f}" for c in CONSTITUENTS for f in ("sin", "cos")]
STATIC = ["lat", "lon", "dist_golden_gate_km"]
ALL = "./basins/all_stations.txt"


def base_cfg(device, epochs):
    split = yaml.safe_load((ROOT / "configs/split_dates.yml").read_text())
    return {
        "run_dir": "./runs",
        "dataset": "generic",
        "data_dir": "./data/nh",
        **split,
        "seed": 42,
        "device": device,
        "num_workers": 0,
        # validate every epoch so we can test the epoch with the lowest validation loss
        "validate_every": 1,
        "validate_n_random_basins": 7,
        "metrics": ["NSE", "RMSE", "Pearson-r", "KGE"],
        "model": "cudalstm",
        "head": "regression",
        "output_activation": "linear",
        "hidden_size": 64,
        "initial_forget_bias": 3,
        "output_dropout": 0.4,
        "optimizer": "Adam",
        "loss": "MSE",
        "learning_rate": {0: 1e-3, int(epochs * 0.5): 5e-4, int(epochs * 0.8): 1e-4},
        "batch_size": 256,
        "epochs": epochs,
        "clip_gradient_norm": 1,
        "seq_length": 168,      # one week of hourly data
        "predict_last_n": 24,
        "log_interval": 5,
        "log_tensorboard": True,
        "log_n_figures": 0,
        "save_weights_every": 1,
        "save_validation_results": False,
        "target_variables": ["water_level"],
        "clip_targets_to_zero": [],
    }


def write(cfg, name):
    cfg = {"experiment_name": name, **cfg}
    path = ROOT / "configs" / f"{name}.yml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print("wrote", path.relative_to(ROOT))


def all_station_cfg(device, epochs, **kw):
    c = base_cfg(device, epochs)
    c.update(train_basin_file=ALL, validation_basin_file=ALL, test_basin_file=ALL,
             static_attributes=STATIC, use_basin_id_encoding=True, **kw)
    return c


def main(device, epochs, loso_epochs):
    write(all_station_cfg(device, epochs, dynamic_inputs=ASTRO), "exp1_astro")

    write(all_station_cfg(device, epochs,
                          lagged_features={"water_level": [24]},
                          dynamic_inputs=ASTRO + ["water_level_shift24"]),
          "exp2_astro_lag24")

    # same as exp1/exp2 plus weather, so any change in error comes from the extra inputs
    write(all_station_cfg(device, epochs, dynamic_inputs=ASTRO + ENV_VARS), "exp1_astro_env")

    write(all_station_cfg(device, epochs,
                          lagged_features={"water_level": [24], **{v: [24] for v in ENV_VARS}},
                          dynamic_inputs=ASTRO + ["water_level_shift24"] + [f"{v}_shift24" for v in ENV_VARS]),
          "exp2_astro_lag24_env")

    bay = (ROOT / "basins/bay_stations.txt").read_text().split()
    for held_out in bay:
        c = base_cfg(device, loso_epochs)
        c.update(train_basin_file=f"./basins/loso_train_wo_{held_out}.txt",
                 validation_basin_file=f"./basins/loso_train_wo_{held_out}.txt",
                 test_basin_file=f"./basins/loso_test_{held_out}.txt",
                 validate_n_random_basins=5,
                 seq_length=72,
                 dynamic_inputs=ASTRO + ["ref_water_level"],
                 static_attributes=STATIC,
                 use_basin_id_encoding=False)  # test station is never seen, so no one-hot
        write(c, f"exp3_loso_{held_out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="mps", help="mps, cpu or cuda:0")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--loso-epochs", type=int, default=8)
    a = p.parse_args()
    main(a.device, a.epochs, a.loso_epochs)
