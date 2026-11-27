"""Evaluate saved agents, record videos and collect behavioural statistics.

Works for both algorithms (detected from the run's config.json).

    # evaluate the final model of one run and save a video
    python evaluate.py runs/dqn/dqn_baseline_s1 --video

    # every finished run, final models, with videos
    python evaluate.py runs/*/*_s1 --video

    # watch learning progress: evaluate + film every intermediate checkpoint
    python evaluate.py runs/ppo/ppo_baseline_s1 --progression --video --episodes 3

Outputs: <run>/eval_<checkpoint>.json and videos/<algo>/<run>__<checkpoint>.mp4

Behavioural statistics (used in the report's Part 3):
  DQN  action frequencies, action-switch rate, LEFT<->RIGHT reversal rate ("twitchiness")
  PPO  action jerk |a_t - a_(t-1)|, effort |a|, saturation share, fall rate, hull angle
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dqn_breakout import evaluate_dqn, load_q_network
from ppo_bipedal import evaluate_ppo, load_agent


def checkpoints_for(run_dir: Path, progression: bool) -> list[Path]:
    ckpts = []
    if progression:
        ckpts = sorted((run_dir / "checkpoints").glob("step_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    final = run_dir / "model.pt"
    if final.exists():
        ckpts.append(final)
    return ckpts


def evaluate_checkpoint(ckpt: Path, algo: str, episodes: int, seed: int, video: str | None,
                        epsilon: float, stochastic: bool) -> dict:
    if algo == "dqn":
        net, cfg = load_q_network(ckpt, device="cpu")
        return evaluate_dqn(net, cfg, episodes, epsilon, seed, device="cpu", video_path=video)
    agent, norm, cfg = load_agent(ckpt)
    return evaluate_ppo(agent, norm, cfg, episodes, seed, deterministic=not stochastic, video_path=video)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", type=Path, help="run directories, e.g. runs/dqn/dqn_baseline_s1")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--video", action="store_true", help="record the first episode to videos/")
    p.add_argument("--video-dir", type=Path, default=Path("videos"))
    p.add_argument("--progression", action="store_true", help="also evaluate every intermediate checkpoint")
    p.add_argument("--epsilon", type=float, default=0.05, help="DQN evaluation epsilon")
    p.add_argument("--stochastic", action="store_true", help="PPO: sample actions instead of using the mean")
    args = p.parse_args(argv)

    for run_dir in args.runs:
        cfg_path = run_dir / "config.json"
        if not cfg_path.exists():
            print(f"skip {run_dir}: no config.json")
            continue
        algo = json.loads(cfg_path.read_text())["algo"]
        for ckpt in checkpoints_for(run_dir, args.progression):
            tag = "final" if ckpt.name == "model.pt" else ckpt.stem
            video = None
            if args.video:
                (args.video_dir / algo).mkdir(parents=True, exist_ok=True)
                video = str(args.video_dir / algo / f"{run_dir.name}__{tag}.mp4")
            res = evaluate_checkpoint(ckpt, algo, args.episodes, args.seed, video, args.epsilon, args.stochastic)
            res["checkpoint"] = str(ckpt)
            out = run_dir / f"eval_{tag}.json"
            out.write_text(json.dumps(res, indent=2))
            extra = (f"switch={res['action_switch_rate']:.2f} reversal={res['left_right_reversal_rate']:.2f}"
                     if algo == "dqn" else
                     f"fall={res['fall_rate']:.0%} jerk={res['action_jerk']:.3f} sat={res['action_saturation']:.2f}")
            print(f"{run_dir.name:<24} {tag:<12} return {res['mean_return']:8.1f} +/- {res['std_return']:6.1f}  "
                  f"{extra}" + (f"  video -> {video}" if video else ""))


if __name__ == "__main__":
    main()
