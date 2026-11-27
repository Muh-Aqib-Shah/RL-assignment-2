"""Turn the CSV logs in runs/ into report figures and a summary table.

    python plot_results.py                       # reads runs/, writes results/
    python plot_results.py --runs-dir runs --out-dir results

Figures (one per ablation group, plus a cross-algorithm comparison):
    results/fig_dqn_target_update.png   return, avg max-Q (probe set), TD loss, Q volatility
    results/fig_dqn_exploration.png     return, avg max-Q, TD loss, epsilon schedule
    results/fig_ppo_clip.png            reward, approx KL, value loss, entropy, ratio spread, expl. var.
    results/fig_ppo_gae.png             same panels for the GAE-lambda study
    results/fig_dqn_vs_ppo.png          learning curves + within-training variance of both baselines
Tables:
    results/summary.csv, results/summary.md

If several seeds exist for a run (runs/<name>_s1, _s2, ...) curves show the
seed mean with a +/-1 std band.
"""

from __future__ import annotations

import argparse
import json
import logging
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from experiments import ABLATION_GROUPS  # noqa: E402

# Validated categorical palette (fixed slot order; baseline is always slot 1).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
DASHES = ["-", (0, (5, 2)), (0, (1.5, 1.5)), (0, (6, 2, 1.5, 2))]  # secondary encoding for print/CVD
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
N_BINS = 60
# Glyphs such as λ fall back to DejaVu Sans, which has no semibold face; that is harmless.
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "font.size": 9,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_2,
    "axes.titlecolor": INK,
    "axes.titlesize": 10,
    "axes.titleweight": "semibold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

steps_fmt = FuncFormatter(lambda x, _: f"{x / 1e3:.0f}k" if x < 1e6 else f"{x / 1e6:.1f}M")


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path)


def load_runs(runs_dir: Path, name: str) -> list[dict]:
    runs = []
    for d in sorted(runs_dir.glob(f"{name}_s*")):
        if not (d / "config.json").exists():
            continue
        ev_path = next((p for p in (d / "eval_final.json", d / "eval.json") if p.exists()), None)
        runs.append({
            "dir": d,
            "config": json.loads((d / "config.json").read_text()),
            "episodes": _read_csv(d / "episodes.csv"),
            "train": _read_csv(d / "train_log.csv"),
            "eval": json.loads(ev_path.read_text()) if ev_path else None,
            "done": (d / "DONE").exists(),
        })
    return runs


# --------------------------------------------------------------------------- #
# Curve helpers
# --------------------------------------------------------------------------- #
def binned(ep: pd.DataFrame, total: int, n_bins: int = N_BINS, col: str = "return"):
    """Mean (and std) of per-episode values inside equal-width step bins."""
    edges = np.linspace(0, total, n_bins + 1)
    centers = 0.5 * (edges[1:] + edges[:-1])
    mean = np.full(n_bins, np.nan)
    std = np.full(n_bins, np.nan)
    if ep.empty:
        return centers, mean, std
    b = np.clip(np.digitize(ep["step"].to_numpy(), edges) - 1, 0, n_bins - 1)
    vals = ep[col].to_numpy(dtype=float)
    for i in range(n_bins):
        v = vals[b == i]
        if v.size:
            mean[i], std[i] = v.mean(), v.std()
    return centers, mean, std


def smooth(y: np.ndarray, frac: float = 0.03) -> np.ndarray:
    y = pd.Series(y, dtype=float)
    w = max(1, int(len(y) * frac))
    return y.rolling(w, min_periods=1, center=True).mean().to_numpy()


def seed_aggregate(xs: list[np.ndarray], ys: list[np.ndarray]):
    """Align several seeds on the shortest x grid; return x, mean, std."""
    n = min(len(x) for x in xs)
    stack = np.vstack([y[:n] for y in ys])
    with warnings.catch_warnings():  # all-NaN bins (no episode ended there) are expected
        warnings.simplefilter("ignore", RuntimeWarning)
        return xs[0][:n], np.nanmean(stack, axis=0), np.nanstd(stack, axis=0)


def total_steps(runs: list[dict]) -> int:
    return int(runs[0]["config"]["total_timesteps"])


def plot_series(ax, runs, k, label, getter, log=False):
    curves = [getter(r) for r in runs]
    curves = [c for c in curves if c is not None and len(c[0])]
    if not curves:
        return
    x, m, s = seed_aggregate([c[0] for c in curves], [c[1] for c in curves])
    color = SERIES[k % len(SERIES)]
    ax.plot(x, m, color=color, lw=1.6, ls=DASHES[k % len(DASHES)], label=label)
    if len(curves) > 1:
        ax.fill_between(x, m - s, m + s, color=color, alpha=0.15, lw=0)
    if log:
        ax.set_yscale("log")


# getters: run -> (x, y)
def g_return(r):
    """Binned mean episodic return, lightly smoothed (3-bin centred window) so the
    trend is readable; the raw spread is shown in fig_dqn_vs_ppo.png."""
    x, m, _ = binned(r["episodes"], int(r["config"]["total_timesteps"]))
    return x, pd.Series(m).rolling(3, min_periods=1, center=True).mean().to_numpy()


def g_train(col, frac=0.03):
    def _g(r):
        t = r["train"]
        if t.empty or col not in t:
            return None
        t = t.dropna(subset=[col])
        return t["step"].to_numpy(), smooth(t[col].to_numpy(), frac)
    return _g


def g_q_volatility(r):
    """Rolling std of step-to-step changes of the probe-set average max-Q:
    how much the value estimates jump between consecutive measurements."""
    t = r["train"].dropna(subset=["probe_max_q"])
    if len(t) < 3:
        return None
    dq = t["probe_max_q"].diff().abs()
    w = max(3, len(t) // 30)
    return t["step"].to_numpy(), dq.rolling(w, min_periods=1, center=True).mean().to_numpy()


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def group_figure(runs_dir: Path, group: str, panels: list[tuple], ncols: int, out: Path, title: str) -> bool:
    members = ABLATION_GROUPS[group]
    loaded = {name: load_runs(runs_dir, name) for name in members}
    if not any(loaded.values()):
        print(f"[plot] {group}: no runs found, skipping")
        return False
    # Colour follows the entity: the baseline is always slot 1 (blue, solid line) in
    # every figure; the variants take the next slots in their legend order.
    variants = [n for n in members if not n.endswith("_baseline")]
    slot = {n: (0 if n.endswith("_baseline") else 1 + variants.index(n)) for n in members}
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.0 * ncols, 2.9 * nrows), squeeze=False)
    for ax, (ptitle, getter, ylabel, log) in zip(axes.flat, panels):
        for name, label in members.items():
            if loaded[name]:
                plot_series(ax, loaded[name], slot[name], label, getter, log)
        ax.set_title(ptitle)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("environment steps")
        ax.xaxis.set_major_formatter(steps_fmt)
    for ax in list(axes.flat)[len(panels):]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.55 / fig.get_figheight()))
    fig.legend(handles, labels, loc="lower left", ncol=len(labels), handlelength=3.0, labelcolor=INK,
               bbox_to_anchor=(0.01, 1 - 0.5 / fig.get_figheight()), borderaxespad=0)
    fig.text(0.01, 1 - 0.12 / fig.get_figheight(), title, ha="left", va="top",
             fontsize=12, fontweight="semibold", color=INK)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] wrote {out}")
    return True


def comparison_figure(runs_dir: Path, out: Path) -> bool:
    """DQN vs PPO baselines: raw learning curves and within-training variance,
    plus both on a common normalised scale (one y-axis, unit-less)."""
    pairs = [("dqn_baseline", "DQN · Breakout", "game score"), ("ppo_baseline", "PPO · BipedalWalker", "episode reward")]
    loaded = {n: load_runs(runs_dir, n) for n, _, _ in pairs}
    if not all(loaded.values()):
        print("[plot] comparison: needs both dqn_baseline and ppo_baseline, skipping")
        return False
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    norm_curves = {}
    for k, (name, label, ylabel) in enumerate(pairs):
        ax = axes[k]
        r = loaded[name][0]
        ep = r["episodes"]
        total = int(r["config"]["total_timesteps"])
        ax.scatter(ep["step"], ep["return"], s=4, color=SERIES[k], alpha=0.12, lw=0, rasterized=True)
        x, m, s = binned(ep, total)
        ax.plot(x, m, color=SERIES[k], lw=1.8, label="bin mean")
        ax.fill_between(x, m - s, m + s, color=SERIES[k], alpha=0.18, lw=0, label="±1 std within bin")
        ax.set_title(label)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("environment steps")
        ax.xaxis.set_major_formatter(steps_fmt)
        ax.legend(loc="upper left", fontsize=8)
        # normalise: 0 = first populated bins (≈ random policy) performance, 1 = best bin
        populated = m[~np.isnan(m)]
        lo, hi = populated[:3].mean(), populated.max()
        rng = max(hi - lo, 1e-8)
        norm_curves[label] = (x / total, (m - lo) / rng, s / rng)

    ax = axes[2]
    for k, (label, (xf, mn, sn)) in enumerate(norm_curves.items()):
        ax.plot(xf, mn, color=SERIES[k], lw=1.8, ls=DASHES[k], label=f"{label}: normalised return")
        ax.plot(xf, sn, color=SERIES[k], lw=1.2, ls=DASHES[2], alpha=0.9, label=f"{label}: within-bin std")
    ax.set_title("Normalised progress vs. variance")
    ax.set_xlabel("fraction of training budget")
    ax.set_ylabel("× (best − initial) return")
    ax.legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] wrote {out}")
    return True


# --------------------------------------------------------------------------- #
# Summary table
# --------------------------------------------------------------------------- #
def summarise(runs_dir: Path) -> pd.DataFrame:
    names = sorted({d.name.rsplit("_s", 1)[0] for d in runs_dir.glob("*_s*") if (d / "config.json").exists()})
    rows = []
    for name in names:
        for r in load_runs(runs_dir, name):
            cfg, ep, tr, ev = r["config"], r["episodes"], r["train"], r["eval"]
            total = int(cfg["total_timesteps"])
            row = {"run": r["dir"].name, "algo": cfg.get("algo"), "finished": r["done"],
                   "steps": int(tr["step"].iloc[-1]) if not tr.empty else 0, "episodes": len(ep)}
            if not ep.empty:
                last = ep[ep["step"] >= 0.9 * total]["return"]
                _, m, _ = binned(ep, total)
                row.update({
                    "final_return(last10%)": last.mean() if len(last) else np.nan,
                    "final_return_std": last.std() if len(last) > 1 else np.nan,
                    "best_bin_return": np.nanmax(m),
                    "auc_mean_return": np.nanmean(m),  # area under learning curve / budget
                })
            if ev:
                row.update({"eval_mean": ev["mean_return"], "eval_std": ev["std_return"]})
            half = tr[tr["step"] >= tr["step"].max() / 2] if not tr.empty else tr
            if cfg.get("algo") == "dqn" and not tr.empty:
                q = tr["probe_max_q"].dropna()
                row.update({
                    "probe_q_final": q.iloc[-1] if len(q) else np.nan,
                    "probe_q_peak": q.max() if len(q) else np.nan,
                    "probe_q_volatility": q.diff().abs().mean() if len(q) > 1 else np.nan,
                    "td_loss_2nd_half": half["td_loss"].mean(),
                })
                if ev:
                    row.update({"switch_rate": ev.get("action_switch_rate"),
                                "lr_reversal_rate": ev.get("left_right_reversal_rate")})
            if cfg.get("algo") == "ppo" and not tr.empty:
                row.update({
                    "kl_mean": tr["approx_kl"].mean(), "kl_p95": tr["approx_kl"].quantile(0.95),
                    "kl_max": tr["approx_kl"].max(), "value_loss_mean": tr["value_loss"].mean(),
                    "entropy_final": tr["entropy"].iloc[-1], "ratio_dev_frac_mean": tr["ratio_dev_frac"].mean(),
                    "nan_skips": int(tr["nan_skips"].iloc[-1]),
                })
                if ev:
                    row.update({"fall_rate": ev.get("fall_rate"), "action_jerk": ev.get("action_jerk"),
                                "action_saturation": ev.get("action_saturation")})
            rows.append(row)
    return pd.DataFrame(rows)


def write_markdown(df: pd.DataFrame, path: Path) -> None:
    lines = ["# Results summary", ""]
    for algo in ("dqn", "ppo"):
        sub = df[df["algo"] == algo].dropna(axis=1, how="all")
        if sub.empty:
            continue
        lines += [f"## {algo.upper()}", "", "| " + " | ".join(sub.columns) + " |",
                  "|" + "---|" * len(sub.columns)]
        for _, row in sub.iterrows():
            cells = [f"{v:.4g}" if isinstance(v, (float, np.floating)) else str(v) for v in row]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Plot results and write a summary table.")
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    args = p.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    R = args.runs_dir

    dqn_common = [
        ("Episodic return (full game score)", g_return, "score", False),
        ("Average max-Q on fixed probe states", g_train("probe_max_q", 0.01), "max_a Q(s,a)", False),
        ("TD loss (Huber)", g_train("td_loss"), "loss", True),
    ]
    group_figure(R, "dqn_target_update",
                 dqn_common + [("Q-value volatility |ΔQ| between logs", g_q_volatility, "|Δ avg max-Q|", False)],
                 2, args.out_dir / "fig_dqn_target_update.png", "DQN · target-network update frequency")
    group_figure(R, "dqn_exploration",
                 dqn_common + [("Exploration rate ε", g_train("epsilon", 0.001), "ε", False)],
                 2, args.out_dir / "fig_dqn_exploration.png", "DQN · ε-greedy exploration schedule")

    ppo_panels = [
        ("Episodic reward", g_return, "reward", False),
        ("Approx. KL(old ‖ new) per update", g_train("approx_kl"), "KL", True),
        ("Value loss", g_train("value_loss"), "loss", True),
        ("Policy entropy", g_train("entropy"), "nats", False),
        ("Share of ratios outside [0.8, 1.2]", g_train("ratio_dev_frac"), "fraction", False),
        ("Explained variance of value fn", g_train("explained_variance"), "R²", False),
    ]
    group_figure(R, "ppo_clip", ppo_panels, 3, args.out_dir / "fig_ppo_clip.png", "PPO · clipping range ε")
    group_figure(R, "ppo_gae", ppo_panels, 3, args.out_dir / "fig_ppo_gae.png", "PPO · GAE λ (advantage horizon)")
    comparison_figure(R, args.out_dir / "fig_dqn_vs_ppo.png")

    df = summarise(R)
    if not df.empty:
        df.to_csv(args.out_dir / "summary.csv", index=False)
        write_markdown(df, args.out_dir / "summary.md")
        print(f"[plot] wrote {args.out_dir / 'summary.csv'} and summary.md")
        with pd.option_context("display.max_columns", 30, "display.width", 200):
            print(df.to_string(index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
