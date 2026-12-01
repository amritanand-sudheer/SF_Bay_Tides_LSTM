"""
Integrated Gradients (Sundararajan et al. 2017) for the exp1/exp2 LSTMs, with and without weather.

For each prediction (last hour of the input window) the attribution of input i is
    IG_i = (x_i - x'_i) * average gradient of f along the straight line from x' to x
with the baseline x' = 0 in normalised space, i.e. every input at its training mean.
The attributions should add up to f(x) - f(x'); the error of that is saved as a check.

Importance of a feature = mean over samples of sum over the input hours of |IG|, in cm.
Features are grouped (tide families, lagged water level, each weather variable, location,
station one-hot) and shown as a % share per station.

Samples per station from the test period: 400 random hours and 200 storm hours
(top 5% of |obs - harmonic|, same as in evaluate.py).

Usage: python src/attributions.py --device mps --steps 256
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from neuralhydrology.datasetzoo import get_dataset
from neuralhydrology.datautils.utils import load_scaler
from neuralhydrology.evaluation.utils import load_basin_id_encoding
from neuralhydrology.modelzoo import get_model
from neuralhydrology.utils.config import Config

from evaluate import INK, INK2, latest_run, load_baseline
from prepare_data import ENV_VARS, REF_STATION, STATION_NAMES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "attributions"

MODELS = {
    "exp1_astro": "Exp 1: tides only",
    "exp1_astro_env": "Exp 1: tides + weather",
    "exp2_astro_lag24": "Exp 2: tides + 24-h-old water level",
    "exp2_astro_lag24_env": "Exp 2: + weather (24 h old)",
}
FAMILIES = {
    "Semidiurnal tides": ["M2", "S2", "N2", "K2", "2N2", "MU2", "NU2", "L2"],
    "Diurnal tides": ["K1", "O1", "P1", "Q1", "J1", "OO1"],
    "Shallow-water tides": ["M3", "MK3", "M4", "MS4", "MN4", "M6"],
    "Long-period tides": ["Mm", "Mf", "MSf", "Sa", "Ssa"],
}
ENV_LABEL = {"water_temp": "Water temperature", "air_pressure": "Air pressure", "air_temp": "Air temperature",
             "wind_u": "Wind (east-west)", "wind_v": "Wind (north-south)", "wind_gust": "Wind gust"}
GROUP_ORDER = (list(FAMILIES) + ["Water level 24 h ago"] + list(ENV_LABEL.values())
               + ["Location (lat/lon/distance)", "Station identity"])


def first(v):
    return v[0] if isinstance(v, list) else v


def constituent(feat):
    return feat.rsplit("_", 1)[0] if feat.endswith(("_sin", "_cos")) else feat


def group_of(feat):
    c = constituent(feat)
    for fam, members in FAMILIES.items():
        if c in members:
            return fam
    base = feat.replace("_shift24", "")
    if base == "water_level":
        return "Water level 24 h ago"
    if base in ENV_LABEL:
        return ENV_LABEL[base]
    if feat in ("lat", "lon", "dist_golden_gate_km"):
        return "Location (lat/lon/distance)"
    if feat == "one_hot":
        return "Station identity"
    raise ValueError(feat)


def load(name, device):
    run = latest_run(name)
    epoch = int((run / "best_epoch.txt").read_text().strip())
    cfg = Config(run / "config.yml")
    cfg.update_config({"device": device, "run_dir": run, "data_dir": ROOT / "data/nh"}, dev_mode=True)
    model = get_model(cfg).to(device)
    model.load_state_dict(torch.load(run / f"model_epoch{epoch:03d}.pt", map_location=device))
    model.eval()
    scaler = load_scaler(run)
    id_to_int = load_basin_id_encoding(run) if cfg.use_basin_id_encoding else {}
    tgt_std = float(scaler["xarray_feature_scale"]["water_level"])  # to convert output back to metres
    return run, epoch, cfg, model, scaler, id_to_int, tgt_std


def pick_dates(sid, rng, n_all, n_storm, start, end):
    b = load_baseline(sid).loc[start:end].dropna(subset=["obs", "harmonic"])
    resid = (b.obs - b.harmonic).abs()
    storm = resid[resid >= resid.quantile(0.95)].index
    all_ = rng.choice(b.index.values, size=min(n_all, len(b)), replace=False)
    st = rng.choice(storm.values, size=min(n_storm, len(storm)), replace=False)
    return pd.DatetimeIndex(all_), pd.DatetimeIndex(st)


def gather(ds, dates, feats, statics, use_one_hot):
    """Stack the samples whose last time step is in dates (skipping any with missing inputs)."""
    want = set(dates.values.astype("datetime64[ns]"))
    xd, xs, oh, got = [], [], [], []
    for i in range(len(ds)):
        smp = ds[i]
        last = np.datetime64(pd.Timestamp(smp["date"][-1]), "ns")
        if last not in want:
            continue
        x = torch.cat([smp["x_d"][f] for f in feats], dim=-1)
        if torch.isnan(x).any():
            continue
        xd.append(x)
        if statics:
            xs.append(smp["x_s"])
        if use_one_hot:
            oh.append(smp["x_one_hot"])
        got.append(last)
    stack = lambda L: torch.stack(L) if L else None
    return stack(xd), stack(xs), stack(oh), pd.DatetimeIndex(got)


def forward(model, feats, xd, xs, oh):
    data = {"x_d": {f: xd[..., i:i + 1] for i, f in enumerate(feats)}}
    if xs is not None:
        data["x_s"] = xs
    if oh is not None:
        data["x_one_hot"] = oh
    return model(data)["y_hat"][:, -1, 0]


def integrated_gradients(model, feats, xd, xs, oh, steps):
    inputs = [t for t in (xd, xs, oh) if t is not None]
    grads = [torch.zeros_like(t) for t in inputs]
    # midpoint rule along the path from 0 to x
    for a in (torch.arange(steps, dtype=torch.float32) + 0.5) / steps:
        scaled = [(a * t).requires_grad_(True) for t in inputs]
        it = iter(scaled)
        args = [next(it) if t is not None else None for t in (xd, xs, oh)]
        out = forward(model, feats, *args)
        for g, d in zip(grads, torch.autograd.grad(out.sum(), scaled)):
            g += d
    attr = [t * g / steps for t, g in zip(inputs, grads)]

    with torch.no_grad():
        f_x = forward(model, feats, xd, xs, oh)
        zeros = [torch.zeros_like(t) if t is not None else None for t in (xd, xs, oh)]
        f_0 = forward(model, feats, *zeros)
    it = iter(attr)
    return [next(it) if t is not None else None for t in (xd, xs, oh)], f_x, f_0


def run(device, steps, n_all, n_storm, batch):
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows_g, rows_c, rows_l, checks = [], [], [], []
    date_sets = {}

    for name in MODELS:
        run_dir, epoch, cfg, model, scaler, id_to_int, tgt_std = load(name, device)
        feats = list(cfg.dynamic_inputs)
        statics = list(cfg.static_attributes)
        to_cm = tgt_std * 100
        print(f"== {name} ({run_dir.name}, epoch {epoch}, {len(feats)} dynamic inputs)", flush=True)

        for sid in STATION_NAMES:
            if sid not in date_sets:  # same hours for every model
                date_sets[sid] = pick_dates(sid, rng, n_all, n_storm,
                                            first(cfg.test_start_date), first(cfg.test_end_date))
            ds = get_dataset(cfg, is_train=False, period="test", basin=sid, scaler=scaler, id_to_int=id_to_int)

            for subset, dates in zip(("all", "storm"), date_sets[sid]):
                xd, xs, oh, got = gather(ds, dates, feats, statics, cfg.use_basin_id_encoding)
                A_d, A_s, A_o, fx, f0 = [], [], [], [], []
                for k in range(0, len(xd), batch):
                    sl = slice(k, k + batch)
                    to = lambda t: t[sl].to(device) if t is not None else None
                    (ad, as_, ao), f_x, f_0 = integrated_gradients(model, feats, to(xd), to(xs), to(oh), steps)
                    A_d.append(ad.cpu())
                    A_s.append(as_.cpu() if as_ is not None else None)
                    A_o.append(ao.cpu() if ao is not None else None)
                    fx.append(f_x.cpu())
                    f0.append(f_0.cpu())

                ad = torch.cat(A_d).numpy() * to_cm             # [samples, hours, features]
                per_feat = dict(zip(feats, np.abs(ad).sum(1).mean(0)))
                signed = dict(zip(feats, ad.sum(1).mean(0)))
                total = ad.sum((1, 2))
                if A_s[0] is not None:
                    as_ = torch.cat(A_s).numpy() * to_cm
                    per_feat.update(zip(statics, np.abs(as_).mean(0)))
                    signed.update(zip(statics, as_.mean(0)))
                    total = total + as_.sum(1)
                if A_o[0] is not None:
                    ao = torch.cat(A_o).numpy() * to_cm
                    per_feat["one_hot"] = np.abs(ao.sum(1)).mean()
                    signed["one_hot"] = ao.sum(1).mean()
                    total = total + ao.sum(1)

                delta = (torch.cat(fx) - torch.cat(f0)).numpy() * to_cm
                checks.append(dict(model=name, station=sid, subset=subset, n=len(got),
                                   mean_abs_delta_cm=np.abs(delta).mean(),
                                   mean_abs_completeness_err_cm=np.abs(total - delta).mean()))

                g = pd.Series(per_feat).groupby(group_of).sum()
                gs = pd.Series(signed).groupby(group_of).sum()
                for grp in g.index:
                    rows_g.append(dict(model=name, station=sid, subset=subset, group=grp,
                                       mean_abs_ig_cm=g[grp], share_pct=100 * g[grp] / g.sum(),
                                       mean_signed_ig_cm=gs[grp]))

                if subset == "all":
                    c = pd.Series({f: v for f, v in per_feat.items() if f.endswith(("_sin", "_cos"))})
                    c = c.groupby(constituent).sum()
                    for con, v in c.items():
                        rows_c.append(dict(model=name, station=sid, constituent=con, mean_abs_ig_cm=v,
                                           share_of_tides_pct=100 * v / c.sum()))
                    # |IG| per input hour, split by input type
                    lag = np.arange(ad.shape[1])[::-1]
                    kinds = {"Tides": [i for i, f in enumerate(feats) if f.endswith(("_sin", "_cos"))],
                             "Water level 24 h ago": [i for i, f in enumerate(feats) if f.startswith("water_level")],
                             "Weather": [i for i, f in enumerate(feats) if f.replace("_shift24", "") in ENV_VARS]}
                    for kind, idx in kinds.items():
                        if idx:
                            prof = np.abs(ad[:, :, idx]).sum(2).mean(0)
                            rows_l += [dict(model=name, station=sid, kind=kind, hours_before=int(h),
                                            mean_abs_ig_cm=float(v)) for h, v in zip(lag, prof)]

                print(f"   {sid} {STATION_NAMES[sid]:<28} {subset:<5} n={len(got):3d}  "
                      f"completeness err {checks[-1]['mean_abs_completeness_err_cm']:.3f} cm "
                      f"(|f(x)-f(x')| {checks[-1]['mean_abs_delta_cm']:.1f} cm)", flush=True)

    G, C, L, K = map(pd.DataFrame, (rows_g, rows_c, rows_l, checks))
    G.to_csv(OUT / "ig_by_group.csv", index=False, float_format="%.4f")
    C.to_csv(OUT / "ig_by_constituent.csv", index=False, float_format="%.4f")
    L.to_csv(OUT / "ig_lookback.csv", index=False, float_format="%.5f")
    K.to_csv(OUT / "ig_completeness_check.csv", index=False, float_format="%.4f")
    figures(G, C, L)
    write_summary(G, C, K)


def station_order():
    # open coast first, then bay stations by distance from the Golden Gate
    info = pd.read_csv(ROOT / "data/nh/station_info.csv", dtype={"gauge_id": str}).set_index("gauge_id")
    order = [REF_STATION] + [s for s in info.sort_values("dist_golden_gate_km").index if s != REF_STATION]
    return order, {s: STATION_NAMES[s].split(" (")[0] for s in order}


def figures(G, C, L):
    order, short = station_order()

    # share of |IG| per input group and station
    fig, axes = plt.subplots(2, 2, figsize=(14, 10.5), sharey=True, sharex=True,
                             gridspec_kw={"hspace": 0.12, "wspace": 0.05})
    for ax, (name, label) in zip(axes.flat, MODELS.items()):
        m = G[(G.model == name) & (G.subset == "all")].pivot(index="group", columns="station", values="share_pct")
        m = m.reindex(GROUP_ORDER).reindex(columns=order)
        im = ax.imshow(m.values, cmap="Blues", vmin=0, vmax=60, aspect="auto")
        for (i, j), v in np.ndenumerate(m.values):
            if np.isnan(v):
                ax.text(j, i, "-", ha="center", va="center", fontsize=8, color=INK2)
            else:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if v > 35 else INK)
        ax.set_xticks(range(len(order)), [short[s] for s in order], rotation=35, ha="right")
        ax.set_yticks(range(len(m.index)), m.index)
        ax.set_title(label, loc="left", fontsize=10, color=INK)
        ax.grid(False)
    fig.colorbar(im, ax=axes, shrink=0.6, label="% of total |attribution| at that station")
    fig.suptitle("Integrated Gradients: which inputs drive each station's prediction "
                 "(test period, open coast to inland, - = not an input)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.savefig(OUT / "fig5_ig_heatmap.png")
    plt.close(fig)

    # how far back the models look
    colors = {"Tides": "#2a78d6", "Water level 24 h ago": "#1baf7a", "Weather": "#eb6834"}
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
    for ax, (name, label) in zip(axes, MODELS.items()):
        d = L[L.model == name].groupby(["kind", "hours_before"]).mean_abs_ig_cm.mean().unstack(0)
        for kind in d.columns:
            ax.plot(d.index, d[kind], color=colors[kind], lw=1.6, label=kind)
        ax.set_title(label, loc="left", fontsize=9.5, color=INK)
        ax.set_xlabel("hours before the predicted hour")
        ax.set_xlim(167, 0)
        ax.set_yscale("log")
    axes[0].set_ylabel("mean |IG| per hour (cm)")
    handles = {}
    for a in axes:
        for h, lab in zip(*a.get_legend_handles_labels()):
            handles[lab] = h
    axes[0].legend(handles.values(), handles.keys(), loc="lower left", bbox_to_anchor=(0, 1.12), ncol=3)
    fig.suptitle("How far back each model looks (average over stations)", x=0.01, ha="left", y=1.12,
                 fontsize=11, color=INK)
    fig.savefig(OUT / "fig6_ig_lookback.png")
    plt.close(fig)

    # weather share, all hours vs storm hours
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    x = np.arange(len(order))
    for ax, name in zip(axes, ["exp1_astro_env", "exp2_astro_lag24_env"]):
        d = G[(G.model == name) & G.group.isin(ENV_LABEL.values())].groupby(["subset", "station"]).share_pct.sum()
        for k, (sub, col, lab) in enumerate([("all", "#9ec5f4", "all hours"), ("storm", "#eb6834", "storm hours")]):
            ax.bar(x + (k - 0.5) * 0.38, d[sub].reindex(order), 0.36, color=col, label=lab)
        ax.set_xticks(x, [short[s] for s in order], rotation=35, ha="right")
        ax.set_title(MODELS[name], loc="left", fontsize=10, color=INK)
    axes[0].set_ylabel("weather share of |attribution| (%)")
    axes[0].legend(loc="upper left")
    fig.suptitle("Weather matters more during storms", x=0.01, ha="left", fontsize=11, color=INK)
    fig.savefig(OUT / "fig7_ig_storm_vs_all.png")
    plt.close(fig)

    # individual constituents for the tides-only model
    m = C[C.model == "exp1_astro"].pivot(index="constituent", columns="station", values="share_of_tides_pct")
    m = m.reindex([c for f in FAMILIES.values() for c in f]).reindex(columns=order)
    fig, ax = plt.subplots(figsize=(8, 8))
    im = ax.imshow(m.values, cmap="Blues", vmin=0, vmax=max(25, np.nanmax(m.values)), aspect="auto")
    for (i, j), v in np.ndenumerate(m.values):
        ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5, color="white" if v > 15 else INK)
    ax.set_xticks(range(len(order)), [short[s] for s in order], rotation=35, ha="right")
    ax.set_yticks(range(len(m.index)), m.index)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.6, label="% of the tidal-input attribution")
    ax.set_title("Exp 1 (tides only): attribution per tidal constituent", loc="left", fontsize=10, color=INK)
    fig.savefig(OUT / "fig8_ig_constituents.png")
    plt.close(fig)


def write_summary(G, C, K):
    order, short = station_order()
    names = [short[s] for s in order]
    md = ["# Integrated Gradients feature attribution\n",
          "Share (%) of the total |attribution| per input group, test period, 400 random hours per station. "
          "Baseline = all inputs at their training mean. Stations go from the open coast inland.\n"]
    for name, label in MODELS.items():
        m = G[(G.model == name) & (G.subset == "all")].pivot(index="group", columns="station", values="share_pct")
        m = m.reindex([g for g in GROUP_ORDER if g in m.index]).reindex(columns=order)
        m.columns = names
        md += [f"## {label} (`{name}`)\n", m.round(1).to_markdown(), "\n"]

    w = G[G.group.isin(ENV_LABEL.values())].groupby(["model", "subset", "station"]).share_pct.sum().unstack()
    w = w.reindex(columns=order)
    w.columns = names
    md += ["## Weather share (%): all hours vs storm hours\n", w.round(1).to_markdown(), "\n"]

    md += ["## Top 5 tidal constituents, Exp 1 tides only (% of tidal attribution)\n"]
    for s in order:
        c = C[(C.model == "exp1_astro") & (C.station == s)].nlargest(5, "share_of_tides_pct")
        md.append(f"- **{short[s]}**: " + ", ".join(f"{r.constituent} {r.share_of_tides_pct:.0f}%"
                                                   for r in c.itertuples()))
    md += ["\n## Completeness check\n",
           "Mean |sum of attributions - (f(x) - f(baseline))| should be small compared to |f(x) - f(baseline)|.\n",
           K.groupby("model")[["mean_abs_delta_cm", "mean_abs_completeness_err_cm"]].mean().round(3).to_markdown(),
           "\n"]
    (OUT / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--steps", type=int, default=256, help="integration steps")
    p.add_argument("--n-all", type=int, default=400)
    p.add_argument("--n-storm", type=int, default=200)
    p.add_argument("--batch", type=int, default=100)
    a = p.parse_args()
    torch.manual_seed(0)
    run(a.device, a.steps, a.n_all, a.n_storm, a.batch)
