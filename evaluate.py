"""
Score the LSTMs and the harmonic baselines on the test period and make the figures.

All methods at a station are scored on the same hours (where obs and every prediction exist).
Metrics: RMSE, NSE, Pearson r, KGE, PBIAS and the timing / height error of high and low water.
"""
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from prepare_data import REF_STATION

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COLORS = {
    "Harmonic (UTide)": "#2a78d6",
    "LSTM astro": "#eb6834",
    "LSTM astro + lag24": "#1baf7a",
    "Harmonic + persist24": "#eda100",
    "LSTM LOSO (unseen station)": "#eb6834",
    "Point Reyes as-is": "#8a8984",
}
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def latest_run(name):
    runs = sorted((ROOT / "runs").glob(f"{name}_[0-9]*"), key=lambda p: p.stat().st_mtime)
    if not runs:
        raise FileNotFoundError(f"no run found for {name} in runs/")
    return runs[-1]


def load_lstm_test(name):
    """{station: predicted water level series} from the test results of a run."""
    run = latest_run(name)
    files = sorted(run.glob("test/model_epoch*/test_results.p"))
    if not files:
        raise FileNotFoundError(f"{run} has no test results, run nh-run evaluate first")
    with open(files[-1], "rb") as f:
        res = pickle.load(f)
    out = {}
    for basin, by_freq in res.items():
        xr_ = next(iter(by_freq.values()))["xr"]
        out[basin] = xr_["water_level_sim"].isel(time_step=-1).to_series()
    return out


def load_baseline(sid):
    return pd.read_csv(RES / "baselines" / f"{sid}.csv", index_col="date", parse_dates=True)


def extrema(s):
    """High and low waters, refined to sub-hour with a parabola through the 3 points around each peak."""
    t_h = ((s.index - s.index[0]) / pd.Timedelta(hours=1)).to_numpy()
    y = s.to_numpy()
    valid = ~np.isnan(y)
    out = {"high": ([], []), "low": ([], [])}
    # look for peaks in each gap-free piece separately
    edges = np.flatnonzero(np.diff(np.r_[0, valid.astype(int), 0]))
    for a, b in zip(edges[::2], edges[1::2]):
        seg = y[a:b]
        if len(seg) < 12:
            continue
        for kind, sign in (("high", 1), ("low", -1)):
            idx, _ = find_peaks(sign * seg, distance=6, prominence=0.1)
            idx = idx[(idx > 0) & (idx < len(seg) - 1)]
            y0, y1, y2 = seg[idx - 1], seg[idx], seg[idx + 1]
            den = y0 - 2 * y1 + y2
            off = np.where(den != 0, 0.5 * (y0 - y2) / np.where(den == 0, 1, den), 0.0)
            out[kind][0].extend(t_h[a + idx] + off)
            out[kind][1].extend(y1 - 0.25 * (y0 - y2) * off)
    return {k: (np.array(v[0]), np.array(v[1])) for k, v in out.items()}


def extrema_errors(obs, sim, max_lag_h=3.0):
    """Mean abs timing error (min) and height error (cm), matching each observed peak to the nearest predicted one."""
    eo, es = extrema(obs), extrema(sim)
    dt, dh = [], []
    for kind in ("high", "low"):
        to, ho = eo[kind]
        ts, hs = es[kind]
        if len(ts) == 0:
            continue
        j = np.abs(to[:, None] - ts[None, :]).argmin(axis=1)
        ok = np.abs(ts[j] - to) <= max_lag_h
        dt.extend((ts[j] - to)[ok])
        dh.extend((hs[j] - ho)[ok])
    return np.mean(np.abs(dt)) * 60, np.mean(np.abs(dh)) * 100


def scores(obs, sim):
    ok = obs.notna() & sim.notna()
    o, s = obs[ok].to_numpy(), sim[ok].to_numpy()
    r = np.corrcoef(o, s)[0, 1]
    alpha, beta = s.std() / o.std(), s.mean() / o.mean()
    timing, height = extrema_errors(obs, sim)
    return {
        "RMSE_cm": 100 * np.sqrt(np.mean((s - o) ** 2)),
        "NSE": 1 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2),
        "Pearson_r": r,
        "KGE": 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2),
        "PBIAS_pct": 100 * np.sum(s - o) / np.sum(o),
        "HW_LW_timing_err_min": timing,
        "HW_LW_height_err_cm": height,
    }


def score_table(frames, methods):
    rows = []
    for sid, df in frames.items():
        df = df.copy()
        mask = df[["obs"] + methods].notna().all(axis=1)
        df.loc[~mask, :] = np.nan   # same hours for every method
        for m in methods:
            rows.append({"station": sid, "method": m, "n_hours": int(mask.sum()), **scores(df.obs, df[m])})
    return pd.DataFrame(rows)


def fig_window(frames, info, methods, path):
    # 5 day window with the biggest non-tidal residual at Alameda
    ref = frames.get("9414750", next(iter(frames.values())))
    resid = (ref.obs - ref["Harmonic (UTide)"]).abs().rolling(24, center=True).mean()
    centre = resid.idxmax()
    w1 = min(centre + pd.Timedelta(days=2.5), ref.index[-1])
    w0 = w1 - pd.Timedelta(days=5)

    fig, axes = plt.subplots(len(frames), 1, figsize=(10, 1.9 * len(frames)), sharex=True)
    for ax, (sid, df) in zip(axes, frames.items()):
        d = df.loc[w0:w1]
        ax.plot(d.index, d.obs, color=INK, lw=2.4, label="Observed", zorder=1)
        for m in methods:
            ax.plot(d.index, d[m], color=COLORS[m], lw=1.6, label=m, zorder=2)
        ax.set_title(f"{info.loc[sid, 'name']} ({sid})", loc="left", fontsize=9, color=INK)
        ax.set_ylabel("m")
    axes[0].legend(ncol=len(methods) + 1, loc="lower left", bbox_to_anchor=(0, 1.25), fontsize=9)
    fig.suptitle(f"Test period, window with largest non-tidal residual ({w0:%d %b %Y} - {w1:%d %b %Y})",
                 x=0.01, ha="left", y=1.0, fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_bars(tab, info, methods, path, title, ylabel="RMSE (cm)", metric="RMSE_cm"):
    stations = list(dict.fromkeys(tab.station))
    x = np.arange(len(stations))
    w = 0.8 / len(methods)
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, m in enumerate(methods):
        vals = [tab[(tab.station == s) & (tab.method == m)][metric].iloc[0] for s in stations]
        ax.bar(x + (i - (len(methods) - 1) / 2) * w, vals, width=w, color=COLORS[m], label=m,
               edgecolor="white", linewidth=1.5)
    ax.set_xticks(x, [f"{info.loc[s, 'name'].split(' (')[0]}\n{s}" for s in stations], fontsize=8)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    ax.set_title(title, loc="left", color=INK)
    ax.legend(ncol=len(methods), loc="upper left", bbox_to_anchor=(0, -0.18), fontsize=9)
    fig.savefig(path)
    plt.close(fig)


def env_comparison(frames, e1e, e2e, info):
    """With vs without the weather inputs. Storm hours = top 5% of |obs - harmonic|."""
    pairs = [("LSTM astro", "LSTM astro + weather", e1e, "Exp 1: tide prediction (weather at same hour)"),
             ("LSTM astro + lag24", "LSTM astro + lag24 + weather", e2e, "Exp 2: 24 h forecast (weather 24 h earlier)")]
    rows = []
    for sid, df in frames.items():
        for base, new, sims, _ in pairs:
            d = df[["obs", "Harmonic (UTide)", base]].join(sims[sid].rename(new), how="inner")
            d = d[d[["obs", base, new]].notna().all(axis=1)]
            resid = (d.obs - d["Harmonic (UTide)"]).abs()
            storm = resid >= resid.quantile(0.95)
            for m in (base, new):
                rows.append({"station": sid, "name": info.loc[sid, "name"], "pair": base, "method": m,
                             "weather": m == new, **scores(d.obs, d[m]),
                             "storm_RMSE_cm": 100 * np.sqrt(((d[m] - d.obs)[storm] ** 2).mean())})
    tab = pd.DataFrame(rows)
    tab.to_csv(RES / "metrics_env_comparison.csv", index=False, float_format="%.4f")

    md = ["## With vs without weather and water temperature\n",
          "Same model, split and test hours, only the inputs change. Negative change means weather helps. "
          "Storm hours are the 5% of test hours with the largest non-tidal residual.\n"]
    cols = ["RMSE_cm", "storm_RMSE_cm", "NSE", "Pearson_r", "PBIAS_pct", "HW_LW_timing_err_min",
            "HW_LW_height_err_cm"]
    for base, new, _, title in pairs:
        t = tab[tab.pair == base]
        mean = t.groupby("method", sort=False)[cols].mean()
        mean.loc["change (with - without)"] = mean.loc[new] - mean.loc[base]
        per = t.pivot(index="name", columns="method", values="RMSE_cm")[[base, new]]
        per["change"] = per[new] - per[base]
        md += [f"### {title}\n", "Mean over 7 stations:\n", mean.round(3).to_markdown(), "\n",
               "RMSE (cm) per station:\n", per.round(2).to_markdown(), "\n"]
        print(title)
        print(mean.round(3).to_string())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, (base, new, _, title) in zip(axes, pairs):
        t = tab[tab.pair == base]
        stations = list(dict.fromkeys(t.station))
        x = np.arange(len(stations))
        for i, (m, col, lab) in enumerate([(base, "#2a78d6", "without weather"), (new, "#eb6834", "with weather")]):
            vals = [t[(t.station == s) & (t.method == m)].RMSE_cm.iloc[0] for s in stations]
            ax.bar(x + (i - 0.5) * 0.38, vals, width=0.38, color=col, label=lab, edgecolor="white", linewidth=1.5)
        ax.set_xticks(x, [info.loc[s, "name"].split(" (")[0].split("-")[0] for s in stations], fontsize=8,
                      rotation=30, ha="right")
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Test RMSE (cm)")
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, 1.22), ncol=2)
    fig.savefig(RES / "fig4_env_comparison.png")
    plt.close(fig)
    return md


def export_predictions(frames, e1e, e2e, info):
    """One csv with obs and every prediction, easier to open than the pickles."""
    rows = []
    for sid, df in frames.items():
        d = df.rename(columns={"obs": "observed", "Harmonic (UTide)": "harmonic",
                               "Harmonic + persist24": "harmonic_persist24",
                               "LSTM astro": "lstm_astro", "LSTM astro + lag24": "lstm_lag24"})
        d["lstm_astro_weather"] = e1e[sid].reindex(d.index)
        d["lstm_lag24_weather"] = e2e[sid].reindex(d.index)
        d = d[["observed", "harmonic", "harmonic_persist24", "lstm_astro", "lstm_astro_weather",
               "lstm_lag24", "lstm_lag24_weather"]]
        d.insert(0, "station_name", info.loc[sid, "name"])
        d.insert(0, "station_id", sid)
        rows.append(d.rename_axis("date").reset_index())
    pd.concat(rows).to_csv(RES / "test_period_predictions.csv", index=False, float_format="%.4f")


def main():
    info = pd.read_csv(ROOT / "data/nh/station_info.csv", dtype={"gauge_id": str}).set_index("gauge_id")
    md = ["# Results (test period)\n"]

    # experiments 1 and 2
    try:
        e1, e2 = load_lstm_test("exp1_astro"), load_lstm_test("exp2_astro_lag24")
    except FileNotFoundError as err:
        print("skipping exp1/exp2:", err)
    else:
        methods = ["Harmonic (UTide)", "LSTM astro", "Harmonic + persist24", "LSTM astro + lag24"]
        frames = {}
        for sid in info.index:
            b = load_baseline(sid)
            df = pd.DataFrame({"obs": b.obs, "Harmonic (UTide)": b.harmonic,
                               "Harmonic + persist24": b.harmonic_persist24})
            df = df.join(e1[sid].rename("LSTM astro"), how="inner").join(e2[sid].rename("LSTM astro + lag24"))
            frames[sid] = df

        tab = score_table(frames, methods)
        tab.insert(1, "name", tab.station.map(info["name"]))
        tab.to_csv(RES / "metrics_exp1_exp2.csv", index=False, float_format="%.4f")
        mean = tab.groupby("method", sort=False).mean(numeric_only=True).drop(columns="n_hours")
        md += ["## Experiments 1 and 2 (all 7 stations)\n",
               "Mean over stations:\n", mean.round(3).to_markdown(), "\n",
               "RMSE (cm) per station:\n",
               tab.pivot(index="name", columns="method", values="RMSE_cm")[methods].round(2).to_markdown(), "\n"]
        fig_window(frames, info, ["Harmonic (UTide)", "LSTM astro", "LSTM astro + lag24"],
                   RES / "fig1_test_window.png")
        fig_bars(tab, info, methods, RES / "fig2_rmse_by_station.png",
                 "Test-period RMSE by station (lower is better)")
        print(mean.round(3).to_string())

        try:
            e1e, e2e = load_lstm_test("exp1_astro_env"), load_lstm_test("exp2_astro_lag24_env")
        except FileNotFoundError as err:
            print("skipping weather comparison:", err)
        else:
            md += env_comparison(frames, e1e, e2e, info)
            export_predictions(frames, e1e, e2e, info)

    # experiment 3, leave one station out
    frames3 = {}
    ref = load_baseline(REF_STATION).obs
    for sid in (ROOT / "basins/bay_stations.txt").read_text().split():
        try:
            sim = load_lstm_test(f"exp3_loso_{sid}")[sid]
        except FileNotFoundError as err:
            print("skipping LOSO", sid, err)
            continue
        b = load_baseline(sid)
        frames3[sid] = pd.DataFrame({"obs": b.obs, "Harmonic (UTide)": b.harmonic,
                                     "Point Reyes as-is": ref}).join(
            sim.rename("LSTM LOSO (unseen station)"), how="inner")

    if frames3:
        methods3 = ["Point Reyes as-is", "LSTM LOSO (unseen station)", "Harmonic (UTide)"]
        tab3 = score_table(frames3, methods3)
        tab3.insert(1, "name", tab3.station.map(info["name"]))
        tab3.to_csv(RES / "metrics_exp3_loso.csv", index=False, float_format="%.4f")
        md += ["## Experiment 3, leave one station out\n",
               "The harmonic fit uses ~10 years of the held-out station's own data, so it is an upper reference "
               "and not something the LOSO model is expected to beat.\n",
               tab3.pivot(index="name", columns="method", values="RMSE_cm")[methods3].round(2).to_markdown(), "\n",
               "NSE:\n",
               tab3.pivot(index="name", columns="method", values="NSE")[methods3].round(3).to_markdown(), "\n"]
        fig_bars(tab3, info, methods3, RES / "fig3_loso.png",
                 "Unseen station: test RMSE (lower is better)")
        print(tab3.pivot(index="name", columns="method", values="RMSE_cm").round(2).to_string())

    epochs = []
    for run in sorted((ROOT / "runs").glob("*_[0-9]*")):
        f = run / "best_epoch.txt"
        if f.exists():
            epochs.append(f"| {run.name} | {f.read_text().strip()} |")
    if epochs:
        md += ["## Epoch used for testing (lowest validation loss)\n", "| run | epoch |", "|---|---|", *epochs, ""]

    (RES / "summary.md").write_text("\n".join(md))
    print("wrote", RES / "summary.md")


if __name__ == "__main__":
    main()
