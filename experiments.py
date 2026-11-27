"""Experiment registry + runner for every baseline and ablation in the assignment.

Each experiment is a named set of overrides on top of the algorithm's default
config (the defaults ARE the baseline). Runs execute in separate processes, are
written to runs/<algo>/<name>_s<seed>/ (algo = dqn or ppo) and are skipped if
already finished (a DONE marker exists), so the suite can be stopped and
restarted at any time.

    python experiments.py list
    python experiments.py run --suite ppo                 # all PPO runs
    python experiments.py run --suite ppo --jobs 2        # two at a time (one CPU core each)
    python experiments.py run --suite dqn                 # all DQN runs
    python experiments.py run --only dqn_baseline ppo_clip_none
    python experiments.py run --suite all --seeds 1 2 3   # extra seeds if you have time
    python experiments.py run --suite ppo --timesteps 20000 --out-dir runs_smoke  # quick test
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from common import fmt_duration

HERE = Path(__file__).resolve().parent

# --------------------------------------------------------------------------- #
# Part 1: DQN on Breakout. Baseline = DQNConfig defaults:
#   hard target copy every 1,000 steps, epsilon 1.0 -> 0.01 linearly over 100k steps.
# --------------------------------------------------------------------------- #
DQN_EXPERIMENTS: dict[str, dict] = {
    "dqn_baseline": {},
    # Ablation 1 - target network update frequency
    "dqn_target_fast": {"target_update_freq": 100},  # ~25 gradient steps: almost no target net
    "dqn_target_slow": {"target_update_freq": 10_000},  # Nature-DQN value
    # Ablation 2 - exploration schedule
    "dqn_eps_aggressive": {"eps_schedule": "exponential", "eps_decay_steps": 50_000},
    "dqn_eps_slow": {"eps_schedule": "linear", "eps_decay_steps": 250_000},
}

# --------------------------------------------------------------------------- #
# Part 2: PPO on BipedalWalker. Baseline = PPOConfig defaults:
#   clip epsilon 0.2, GAE lambda 0.95.
# --------------------------------------------------------------------------- #
PPO_EXPERIMENTS: dict[str, dict] = {
    "ppo_baseline": {},
    # Ablation 1 - clipping range
    "ppo_clip_tight": {"clip_coef": 0.1},
    "ppo_clip_loose": {"clip_coef": 0.4},
    "ppo_clip_none": {"clip_coef": 0.0},
    # Ablation 2 - GAE lambda
    "ppo_gae_high": {"gae_lambda": 0.99},
    "ppo_gae_low": {"gae_lambda": 0.90},
}

# Used by plot_results.py: which runs go on the same axes, and their legend labels.
ABLATION_GROUPS: dict[str, dict[str, str]] = {
    "dqn_target_update": {
        "dqn_target_fast": "fast: copy every 100 steps",
        "dqn_baseline": "baseline: every 1,000 steps",
        "dqn_target_slow": "slow: every 10,000 steps",
    },
    "dqn_exploration": {
        "dqn_eps_aggressive": "aggressive: exponential, 50k steps",
        "dqn_baseline": "baseline: linear, 100k steps",
        "dqn_eps_slow": "slow: linear, 250k steps",
    },
    "ppo_clip": {
        "ppo_clip_tight": "tight: clip 0.1",
        "ppo_baseline": "baseline: clip 0.2",
        "ppo_clip_loose": "loose: clip 0.4",
        "ppo_clip_none": "no clipping",
    },
    "ppo_gae": {
        "ppo_gae_low": "short horizon: λ = 0.90",
        "ppo_baseline": "baseline: λ = 0.95",
        "ppo_gae_high": "long horizon: λ = 0.99",
    },
}


def registry() -> dict[str, tuple[str, dict]]:
    reg = {name: ("dqn_breakout.py", o) for name, o in DQN_EXPERIMENTS.items()}
    reg.update({name: ("ppo_bipedal.py", o) for name, o in PPO_EXPERIMENTS.items()})
    return reg


def build_command(script: str, name: str, overrides: dict, seed: int, out_dir: str, extra: dict) -> list[str]:
    cmd = [sys.executable, str(HERE / script), "--exp-name", name, "--seed", str(seed), "--out-dir", out_dir]
    for key, value in {**overrides, **extra}.items():
        cmd += ["--" + key.replace("_", "-"), str(value)]
    return cmd


def _last_progress_line(log_path: Path) -> str:
    """Most recent progress line a training script printed to its log file."""
    try:
        lines = [ln for ln in log_path.read_text(errors="replace").splitlines() if ln.startswith("[")]
    except OSError:
        return f"{log_path.name}: (no output yet)"
    return lines[-1] if lines else f"{log_path.name}: (starting...)"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run the assignment's experiments.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="show all experiments and their overrides")
    run = sub.add_parser("run", help="run experiments sequentially")
    run.add_argument("--suite", choices=["dqn", "ppo", "all"], default=None)
    run.add_argument("--only", nargs="+", default=None, help="explicit experiment names")
    run.add_argument("--seeds", nargs="+", type=int, default=[1])
    run.add_argument("--out-dir", default="runs")
    run.add_argument("--timesteps", type=int, default=None, help="override total timesteps (for smoke tests)")
    run.add_argument("--jobs", type=int, default=1, help="experiments to run in parallel (PPO uses ~1 core each)")
    run.add_argument("--status-every", type=float, default=300, help="seconds between progress lines (--jobs > 1)")
    run.add_argument("--force", action="store_true", help="re-run even if a DONE marker exists")
    run.add_argument("--dry-run", action="store_true", help="print commands without running them")
    run.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE",
                     help="extra config overrides applied to every selected run, e.g. --set device=cuda")
    args = parser.parse_args(argv)

    reg = registry()
    if args.command == "list":
        for name, (script, overrides) in reg.items():
            print(f"{name:<20} {script:<16} {overrides or '(defaults = baseline)'}")
        return 0

    if args.only:
        unknown = [n for n in args.only if n not in reg]
        if unknown:
            parser.error(f"unknown experiments: {unknown}. Use `python experiments.py list`.")
        names = args.only
    elif args.suite:
        prefix = {"dqn": ("dqn_",), "ppo": ("ppo_",), "all": ("dqn_", "ppo_")}[args.suite]
        names = [n for n in reg if n.startswith(prefix)]
    else:
        parser.error("give --suite or --only")

    extra = {}
    if args.timesteps:
        extra["total_timesteps"] = args.timesteps
    for kv in args.set:
        key, _, value = kv.partition("=")
        extra[key.strip()] = value.strip()

    pending = []
    for name, seed in [(n, s) for s in args.seeds for n in names]:
        run_root = Path(args.out_dir) / name.split("_", 1)[0]  # runs/dqn/... and runs/ppo/...
        if (run_root / f"{name}_s{seed}" / "DONE").exists() and not args.force:
            print(f"{name} seed={seed}: already done, skipping")
            continue
        script, overrides = reg[name]
        pending.append((name, seed, run_root, build_command(script, name, overrides, seed, str(run_root), extra)))

    t0 = time.time()
    failures: list[tuple] = []
    running: list[tuple] = []  # (name, seed, Popen, start, log_handle)
    last_status = time.time()
    total = len(pending)
    try:
        while pending or running:
            while pending and len(running) < args.jobs:
                name, seed, run_root, cmd = pending.pop(0)
                print(f"\n[start {total - len(pending)}/{total}] {' '.join(cmd[1:])}", flush=True)
                if args.dry_run:
                    continue
                run_root.mkdir(parents=True, exist_ok=True)
                log = None
                if args.jobs > 1:  # interleaved output is unreadable: send each run to its own log
                    log = open(run_root / f"{name}_s{seed}.log", "w")
                    print(f"  output -> {log.name}")
                env = {**os.environ, "PYTHONUNBUFFERED": "1"}  # so the log file shows live progress
                proc = subprocess.Popen(cmd, cwd=HERE, env=env, stdout=log,
                                        stderr=subprocess.STDOUT if log else None)
                running.append((name, seed, proc, time.time(), log))
            for item in list(running):
                name, seed, proc, start, log = item
                rc = proc.poll()
                if rc is None:
                    continue
                running.remove(item)
                if log:
                    log.close()
                print(f"[done] {name} seed={seed} exited with {rc} after {fmt_duration(time.time() - start)}",
                      flush=True)
                if rc != 0:
                    failures.append((name, seed, rc))
            if args.jobs > 1 and running and time.time() - last_status >= args.status_every:
                last_status = time.time()
                for name, seed, _, start, log in running:
                    print(f"  [{fmt_duration(time.time() - start)}] {_last_progress_line(Path(log.name))}", flush=True)
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nInterrupted - stopping running experiments (partial results are saved by each run).")
        for _, _, proc, _, _ in running:
            proc.wait()
        return 130
    print(f"\nSuite finished in {fmt_duration(time.time() - t0)}. Failures: {failures or 'none'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
