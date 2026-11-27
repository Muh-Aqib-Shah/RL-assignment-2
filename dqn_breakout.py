"""Part 1 - Deep Q-Network (DQN) on Atari Breakout (ALE/Breakout-v5).

Implements the Nature-DQN recipe (Mnih et al., 2015) from scratch in PyTorch:

  * Experience replay       FrameReplayBuffer (replay_buffer.py), 100k transitions
  * Target network          periodic hard copy every `target_update_freq` env steps
                            (or Polyak averaging with `tau` if --target-update soft)
  * epsilon-greedy schedule linear or exponential decay (--eps-schedule)
  * Huber TD loss, Adam, gradient clipping

Diagnostics written to runs/<exp>_s<seed>/:
  episodes.csv   one row per full game: step, return (true score), length, epsilon
  train_log.csv  every `log_interval` steps: TD-loss, mean Q(s,a) on the batch,
                 mean target value, mean max-Q on a FIXED probe set of states
                 (the Q-value-over-time curve of Mnih et al. Fig. 2), grad-norm, SPS
  model.pt, checkpoints/step_*.pt, eval.json

Usage:
    python dqn_breakout.py --exp-name dqn_baseline
    python dqn_breakout.py --exp-name dqn_target_slow --target-update-freq 10000
    python dqn_breakout.py --help
"""

from __future__ import annotations

import dataclasses
import json
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from atari_wrappers import make_breakout_env
from common import (
    CSVLogger,
    Timer,
    configure_torch_threads,
    fmt_duration,
    make_run_dir,
    mark_done,
    parse_config,
    pick_device,
    save_config,
    set_seed,
)
from replay_buffer import FrameReplayBuffer


def arg(default, help_text: str):
    return field(default=default, metadata={"help": help_text})


@dataclass
class DQNConfig:
    # experiment
    exp_name: str = arg("dqn_baseline", "run name; output goes to <out-dir>/<exp-name>_s<seed>")
    seed: int = arg(1, "random seed")
    out_dir: str = arg("runs", "root directory for run outputs")
    device: str = arg("auto", "auto | cpu | cuda")
    torch_threads: int = arg(0, "torch CPU threads (0 = torch default)")
    # environment
    env_id: str = arg("ALE/Breakout-v5", "gymnasium environment id")
    sticky_action_prob: float = arg(0.25, "ALE v5 sticky-action probability")
    frame_stack: int = arg(4, "number of stacked frames")
    # algorithm
    total_timesteps: int = arg(500_000, "agent steps (each = 4 emulator frames)")
    learning_rate: float = arg(1e-4, "Adam learning rate")
    buffer_size: int = arg(100_000, "replay buffer capacity (transitions)")
    batch_size: int = arg(32, "minibatch size")
    gamma: float = arg(0.99, "discount factor")
    learning_starts: int = arg(20_000, "random-ish steps before gradient updates start")
    train_freq: int = arg(4, "env steps per gradient update")
    max_grad_norm: float = arg(10.0, "gradient-norm clip")
    # target network (ablation 1)
    target_update: str = arg("hard", "hard = copy weights every N steps; soft = Polyak with tau")
    target_update_freq: int = arg(1_000, "env steps between hard target copies")
    tau: float = arg(0.005, "Polyak coefficient per gradient step (soft mode only)")
    # exploration (ablation 2)
    eps_schedule: str = arg("linear", "linear | exponential")
    eps_start: float = arg(1.0, "initial epsilon")
    eps_end: float = arg(0.01, "final epsilon")
    eps_decay_steps: int = arg(100_000, "steps over which epsilon reaches eps_end")
    # logging / evaluation
    log_interval: int = arg(1_000, "steps between train_log.csv rows")
    probe_size: int = arg(512, "number of fixed states used to track average max-Q")
    save_interval: int = arg(100_000, "steps between checkpoints (0 = only final)")
    eval_episodes: int = arg(10, "full games played by the final evaluation (0 = skip)")
    eval_epsilon: float = arg(0.05, "epsilon used during evaluation")


# --------------------------------------------------------------------------- #
# Model / schedules
# --------------------------------------------------------------------------- #
class QNetwork(nn.Module):
    """Nature-DQN convolutional Q-network: (4, 84, 84) uint8 -> Q(s, .)."""

    def __init__(self, n_actions: int, in_channels: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.float() / 255.0)


def epsilon_at(step: int, cfg: DQNConfig) -> float:
    frac = min(1.0, step / max(1, cfg.eps_decay_steps))
    if cfg.eps_schedule == "linear":
        return cfg.eps_start + frac * (cfg.eps_end - cfg.eps_start)
    if cfg.eps_schedule == "exponential":
        # Geometric decay that reaches eps_end exactly at eps_decay_steps.
        # Front-loaded: most of the drop happens in the first few thousand steps.
        return cfg.eps_start * (cfg.eps_end / cfg.eps_start) ** frac
    raise ValueError(f"unknown eps_schedule {cfg.eps_schedule!r}")


@torch.no_grad()
def soft_update(target: nn.Module, online: nn.Module, tau: float) -> None:
    for tp, op in zip(target.parameters(), online.parameters()):
        tp.mul_(1.0 - tau).add_(op, alpha=tau)


def select_action(q_net: QNetwork, obs: np.ndarray, epsilon: float, n_actions: int, rng, device) -> int:
    if rng.random() < epsilon:
        return int(rng.integers(n_actions))
    with torch.inference_mode():
        q = q_net(torch.from_numpy(np.asarray(obs)[None]).to(device))
    return int(q.argmax(dim=1).item())


# --------------------------------------------------------------------------- #
# Evaluation (also used by evaluate.py)
# --------------------------------------------------------------------------- #
def evaluate_dqn(
    q_net: QNetwork,
    cfg: DQNConfig,
    episodes: int,
    epsilon: float,
    seed: int,
    device,
    video_path: str | None = None,
    max_steps_per_game: int = 27_000,
) -> dict:
    """Play full games (all 5 lives) and collect returns + behavioural statistics."""
    env = make_breakout_env(
        cfg.env_id,
        seed=seed,
        sticky_action_prob=cfg.sticky_action_prob,
        frame_stack=cfg.frame_stack,
        render_mode="rgb_array" if video_path else None,
    )
    meanings = env.unwrapped.get_action_meanings()
    rng = np.random.default_rng(seed)
    q_net.eval()
    returns, lengths, frames = [], [], []
    counts: Counter = Counter()
    switches = reversals = decisions = 0
    q_max_vals = []
    obs, _ = env.reset(seed=seed)
    for ep in range(episodes):
        prev_a, steps = None, 0
        while True:
            if rng.random() < epsilon:
                a = int(rng.integers(env.action_space.n))
            else:
                with torch.inference_mode():
                    q = q_net(torch.from_numpy(np.asarray(obs)[None]).to(device))
                a = int(q.argmax(1).item())
                q_max_vals.append(float(q.max().item()))
            counts[meanings[a]] += 1
            if prev_a is not None:
                decisions += 1
                switches += a != prev_a
                reversals += {meanings[a], meanings[prev_a]} == {"LEFT", "RIGHT"}
            prev_a = a
            obs, _, term, trunc, info = env.step(a)
            steps += 1
            if video_path and ep == 0:
                frames.append(env.render())
            if "episode" in info:
                returns.append(float(info["episode"]["r"]))
                lengths.append(int(info["episode"]["l"]))
                obs, _ = env.reset()
                break
            if term or trunc:
                obs, _ = env.reset()
            if steps >= max_steps_per_game:  # agent stuck (should not happen with FireReset)
                returns.append(float(env.get_wrapper_attr("episode_returns")))
                lengths.append(steps)
                env.set_wrapper_attr("was_real_done", True)  # force a real reset, not a life reset
                obs, _ = env.reset()
                break
    env.close()
    if video_path and frames:
        write_video(frames, video_path, fps=30, scale=3)
    total = sum(counts.values())
    return {
        "episodes": episodes,
        "epsilon": epsilon,
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "max_return": float(np.max(returns)),
        "min_return": float(np.min(returns)),
        "mean_length": float(np.mean(lengths)),
        "returns": returns,
        "action_freq": {m: counts[m] / total for m in meanings},
        "action_switch_rate": switches / max(1, decisions),
        "left_right_reversal_rate": reversals / max(1, decisions),
        "mean_max_q": float(np.mean(q_max_vals)) if q_max_vals else None,
    }


def write_video(frames, path: str, fps: int = 30, scale: int = 1) -> None:
    import imageio.v2 as imageio

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(path, fps=fps, codec="libx264", quality=8, macro_block_size=1) as w:
        for f in frames:
            if scale > 1:
                f = np.repeat(np.repeat(f, scale, axis=0), scale, axis=1)
            w.append_data(f)


def load_q_network(path: str | Path, device="cpu") -> tuple[QNetwork, DQNConfig]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = DQNConfig(**ckpt["config"])
    net = QNetwork(ckpt["n_actions"], cfg.frame_stack).to(device)
    net.load_state_dict(ckpt["q_net"])
    return net, cfg


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train(cfg: DQNConfig) -> Path:
    set_seed(cfg.seed)
    configure_torch_threads(cfg.torch_threads)
    device = pick_device(cfg.device)
    run_dir = make_run_dir(cfg.out_dir, cfg.exp_name, cfg.seed)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    save_config(cfg, run_dir, {"algo": "dqn", "device_used": str(device)})

    env = make_breakout_env(cfg.env_id, seed=cfg.seed, sticky_action_prob=cfg.sticky_action_prob, frame_stack=cfg.frame_stack)
    n_actions = env.action_space.n
    q_net = QNetwork(n_actions, cfg.frame_stack).to(device)
    target_net = QNetwork(n_actions, cfg.frame_stack).to(device)
    target_net.load_state_dict(q_net.state_dict())
    target_net.eval()
    optimizer = torch.optim.Adam(q_net.parameters(), lr=cfg.learning_rate, foreach=True)
    rb = FrameReplayBuffer(cfg.buffer_size, stack=cfg.frame_stack, device=device, seed=cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    ep_log = CSVLogger(run_dir / "episodes.csv")
    train_log = CSVLogger(run_dir / "train_log.csv")
    print(f"[{cfg.exp_name}] device={device} replay buffer={rb.nbytes() / 2**30:.2f} GiB -> {run_dir}")

    # Accumulators reset every log_interval
    acc = {"td_loss": [], "q_taken": [], "target_q": [], "grad_norm": []}
    recent_returns: deque = deque(maxlen=20)
    n_games = n_updates = n_target_updates = 0
    probe_obs: torch.Tensor | None = None
    timer = Timer()
    last_log_time, last_log_step = timer.elapsed(), 0
    interrupted = False

    def save(path: Path, step: int) -> None:
        torch.save(
            {"q_net": q_net.state_dict(), "config": dataclasses.asdict(cfg), "n_actions": n_actions, "step": step},
            path,
        )

    obs, _ = env.reset(seed=cfg.seed)
    global_step = 0
    try:
        for global_step in range(1, cfg.total_timesteps + 1):
            eps = epsilon_at(global_step, cfg)
            action = select_action(q_net, obs, eps, n_actions, rng, device)
            next_obs, reward, terminated, truncated, info = env.step(action)

            if "episode" in info:  # a full game (5 lives) just ended
                n_games += 1
                ret = float(info["episode"]["r"])
                recent_returns.append(ret)
                ep_log.log({
                    "step": global_step, "game": n_games, "return": ret,
                    "length": int(info["episode"]["l"]), "epsilon": eps, "time": timer.elapsed(),
                })

            rb.add(obs, action, reward, next_obs, terminated, truncated)
            obs = next_obs
            if terminated or truncated:
                obs, _ = env.reset()

            # ---------------- learning ----------------
            if global_step > cfg.learning_starts:
                if probe_obs is None:
                    # Fixed set of states (collected under the near-random early
                    # policy) on which we track max_a Q(s, a) for the whole run.
                    probe_idx = rb.sample_indices(cfg.probe_size)
                    probe_obs = torch.from_numpy(rb.get(probe_idx)[0]).to(device)

                if global_step % cfg.train_freq == 0:
                    batch = rb.sample(cfg.batch_size)
                    with torch.no_grad():
                        next_q = target_net(batch.next_obs).max(dim=1).values
                        td_target = batch.rewards + cfg.gamma * next_q * (1.0 - batch.dones)
                    q_taken = q_net(batch.obs).gather(1, batch.actions[:, None]).squeeze(1)
                    loss = F.smooth_l1_loss(q_taken, td_target)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    grad_norm = nn.utils.clip_grad_norm_(q_net.parameters(), cfg.max_grad_norm)
                    optimizer.step()
                    n_updates += 1
                    acc["td_loss"].append(loss.item())
                    acc["q_taken"].append(q_taken.mean().item())
                    acc["target_q"].append(td_target.mean().item())
                    acc["grad_norm"].append(float(grad_norm))
                    if cfg.target_update == "soft":
                        soft_update(target_net, q_net, cfg.tau)

                if cfg.target_update == "hard" and global_step % cfg.target_update_freq == 0:
                    target_net.load_state_dict(q_net.state_dict())
                    n_target_updates += 1

            # ---------------- logging ----------------
            if global_step % cfg.log_interval == 0:
                now = timer.elapsed()
                sps = (global_step - last_log_step) / max(1e-6, now - last_log_time)
                last_log_time, last_log_step = now, global_step
                row = {
                    "step": global_step, "epsilon": eps, "games": n_games,
                    "return_mean20": np.mean(recent_returns) if recent_returns else np.nan,
                    "td_loss": np.mean(acc["td_loss"]) if acc["td_loss"] else np.nan,
                    "q_taken": np.mean(acc["q_taken"]) if acc["q_taken"] else np.nan,
                    "target_q": np.mean(acc["target_q"]) if acc["target_q"] else np.nan,
                    "grad_norm": np.mean(acc["grad_norm"]) if acc["grad_norm"] else np.nan,
                    "probe_max_q": np.nan, "probe_max_q_std": np.nan,
                    "updates": n_updates, "target_updates": n_target_updates,
                    "sps": sps, "time": now,
                }
                if probe_obs is not None:
                    with torch.inference_mode():
                        pq = torch.cat([q_net(chunk) for chunk in probe_obs.split(128)]).max(dim=1).values
                    row["probe_max_q"] = pq.mean().item()
                    row["probe_max_q_std"] = pq.std().item()
                train_log.log(row)
                acc = {k: [] for k in acc}
                if global_step % (cfg.log_interval * 10) == 0:
                    eta = (cfg.total_timesteps - global_step) / max(sps, 1e-6)
                    print(
                        f"[{cfg.exp_name}] step {global_step:>7}/{cfg.total_timesteps} "
                        f"eps={eps:.3f} games={n_games} ret20={row['return_mean20']:.1f} "
                        f"loss={row['td_loss']:.4f} probeQ={row['probe_max_q']:.3f} "
                        f"sps={sps:.0f} eta={fmt_duration(eta)}",
                        flush=True,
                    )

            if cfg.save_interval and global_step % cfg.save_interval == 0:
                save(run_dir / "checkpoints" / f"step_{global_step}.pt", global_step)
    except KeyboardInterrupt:
        interrupted = True
        print(f"\n[{cfg.exp_name}] interrupted at step {global_step}; saving partial results.")

    save(run_dir / "model.pt", global_step)
    env.close()
    ep_log.close()
    train_log.close()
    train_time = timer.elapsed()

    eval_result = None
    if cfg.eval_episodes > 0 and not interrupted:
        print(f"[{cfg.exp_name}] evaluating final policy over {cfg.eval_episodes} games ...", flush=True)
        eval_result = evaluate_dqn(q_net, cfg, cfg.eval_episodes, cfg.eval_epsilon, seed=cfg.seed + 10_000, device=device)
        with open(run_dir / "eval.json", "w") as fh:
            json.dump(eval_result, fh, indent=2)
        print(f"[{cfg.exp_name}] eval return {eval_result['mean_return']:.1f} +/- {eval_result['std_return']:.1f}")

    if not interrupted:
        mark_done(run_dir, {
            "steps": global_step, "games": n_games, "train_time_s": train_time,
            "eval_mean_return": eval_result["mean_return"] if eval_result else None,
        })
    print(f"[{cfg.exp_name}] finished in {fmt_duration(train_time)}")
    return run_dir


if __name__ == "__main__":
    train(parse_config(DQNConfig, description=__doc__.split("\n")[0]))
