"""Part 2 - Proximal Policy Optimization (PPO) on BipedalWalker-v3.

Continuous-action PPO (Schulman et al., 2017) written from scratch in PyTorch:

  * Diagonal-Gaussian policy, state-independent log-std, separate actor/critic MLPs
  * Clipped surrogate objective      L = E[min(r*A, clip(r, 1-eps, 1+eps)*A)]
                                     (--clip-coef 0 disables clipping entirely)
  * Generalized Advantage Estimation (--gae-lambda)
  * Running observation normalisation + reward scaling, correct bootstrapping
    on time-limit truncation (1600 steps)

Diagnostics written to runs/<exp>_s<seed>/:
  episodes.csv   one row per episode: step, return, length, fell
  train_log.csv  one row per PPO update: approx KL, value loss, policy entropy,
                 clip fraction, policy loss, explained variance, action std, SPS
  model.pt, checkpoints/step_*.pt, eval.json

Usage:
    python ppo_bipedal.py --exp-name ppo_baseline
    python ppo_bipedal.py --exp-name ppo_clip_none --clip-coef 0
    python ppo_bipedal.py --help
"""

from __future__ import annotations

import dataclasses
import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from common import (
    CSVLogger,
    RunningMeanStd,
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


def arg(default, help_text: str):
    return field(default=default, metadata={"help": help_text})


@dataclass
class PPOConfig:
    # experiment
    exp_name: str = arg("ppo_baseline", "run name; output goes to <out-dir>/<exp-name>_s<seed>")
    seed: int = arg(1, "random seed")
    out_dir: str = arg("runs", "root directory for run outputs")
    device: str = arg("cpu", "cpu | cuda | auto (small MLPs are usually fastest on CPU)")
    torch_threads: int = arg(1, "torch CPU threads (small MLPs run fastest single-threaded)")
    # environment
    env_id: str = arg("BipedalWalker-v3", "gymnasium environment id")
    hardcore: bool = arg(False, "use the hardcore terrain (stumps, pits, ladders)")
    # algorithm
    total_timesteps: int = arg(500_000, "total environment steps (summed over all envs)")
    num_envs: int = arg(8, "parallel environments")
    num_steps: int = arg(256, "rollout length per environment per update")
    learning_rate: float = arg(3e-4, "Adam learning rate")
    anneal_lr: bool = arg(True, "linearly anneal the learning rate to 0")
    gamma: float = arg(0.99, "discount factor")
    gae_lambda: float = arg(0.95, "GAE lambda (ablation 2)")
    num_minibatches: int = arg(32, "minibatches per epoch")
    update_epochs: int = arg(10, "optimisation epochs per rollout")
    clip_coef: float = arg(0.2, "PPO clip range epsilon (ablation 1); <= 0 disables clipping")
    clip_vloss: bool = arg(False, "also clip the value loss (off so the clip ablation only touches the policy)")
    ent_coef: float = arg(0.0, "entropy bonus coefficient")
    vf_coef: float = arg(0.5, "value loss coefficient")
    max_grad_norm: float = arg(0.5, "gradient-norm clip")
    target_kl: float = arg(0.0, "early-stop epochs when KL exceeds this (0 = never)")
    norm_obs: bool = arg(True, "running observation normalisation")
    norm_reward: bool = arg(True, "scale rewards by running std of discounted return")
    hidden_size: int = arg(64, "MLP hidden width")
    # logging / evaluation
    save_interval: int = arg(100_000, "steps between checkpoints (0 = only final)")
    eval_episodes: int = arg(10, "deterministic evaluation episodes at the end (0 = skip)")

    @property
    def batch_size(self) -> int:
        return self.num_envs * self.num_steps

    @property
    def minibatch_size(self) -> int:
        return self.batch_size // self.num_minibatches


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def layer_init(layer: nn.Linear, std: float = np.sqrt(2), bias: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


class Agent(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 64):
        super().__init__()
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, 1), std=1.0),
        )
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, act_dim), std=0.01),
        )
        self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x).squeeze(-1)

    def distribution(self, x: torch.Tensor) -> Normal:
        mean = self.actor_mean(x)
        return Normal(mean, self.actor_logstd.expand_as(mean).exp())

    def get_action_and_value(self, x: torch.Tensor, action: torch.Tensor | None = None):
        dist = self.distribution(x)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action).sum(-1), dist.entropy().sum(-1), self.get_value(x)


class ObsNormalizer:
    def __init__(self, shape, enabled: bool = True, clip: float = 10.0):
        self.rms = RunningMeanStd(shape)
        self.enabled, self.clip = enabled, clip

    def update(self, x: np.ndarray) -> None:
        if self.enabled:
            self.rms.update(x)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if not self.enabled:
            return x.astype(np.float32)
        z = (x - self.rms.mean) / np.sqrt(self.rms.var + 1e-8)
        return np.clip(z, -self.clip, self.clip).astype(np.float32)


class RewardScaler:
    """Divide rewards by the running std of the discounted return (gymnasium's
    NormalizeReward), which keeps the value targets O(1) despite the -100 fall."""

    def __init__(self, num_envs: int, gamma: float, enabled: bool = True, clip: float = 10.0):
        self.ret = np.zeros(num_envs)
        self.rms = RunningMeanStd(())
        self.gamma, self.enabled, self.clip = gamma, enabled, clip

    def __call__(self, rewards: np.ndarray, dones: np.ndarray) -> np.ndarray:
        if not self.enabled:
            return rewards.astype(np.float32)
        self.ret = self.ret * self.gamma + rewards
        self.rms.update(self.ret)
        scaled = rewards / np.sqrt(self.rms.var + 1e-8)
        self.ret[dones] = 0.0
        return np.clip(scaled, -self.clip, self.clip).astype(np.float32)


class SimpleVecEnv:
    """N copies of the env stepped in-process. When a sub-env finishes, it is
    reset immediately and its terminal observation is returned in `final_obs`
    (needed to bootstrap the value of time-limit truncations)."""

    def __init__(self, env_id: str, n: int, hardcore: bool):
        self.envs = [gym.make(env_id, hardcore=hardcore) for _ in range(n)]
        self.n = n
        self.obs_dim = self.envs[0].observation_space.shape[0]
        self.act_dim = self.envs[0].action_space.shape[0]

    def reset(self, seed: int) -> np.ndarray:
        return np.stack([e.reset(seed=seed + i)[0] for i, e in enumerate(self.envs)])

    def step(self, actions: np.ndarray):
        obs = np.empty((self.n, self.obs_dim), dtype=np.float64)
        final_obs = np.full((self.n, self.obs_dim), np.nan)
        rew = np.empty(self.n)
        term = np.zeros(self.n, dtype=bool)
        trunc = np.zeros(self.n, dtype=bool)
        for i, env in enumerate(self.envs):
            o, r, te, tr, _ = env.step(actions[i])
            rew[i], term[i], trunc[i] = r, te, tr
            if te or tr:
                final_obs[i] = o
                o, _ = env.reset()
            obs[i] = o
        return obs, rew, term, trunc, final_obs

    def close(self):
        for e in self.envs:
            e.close()


# --------------------------------------------------------------------------- #
# Evaluation (also used by evaluate.py)
# --------------------------------------------------------------------------- #
def evaluate_ppo(
    agent: Agent,
    obs_norm: ObsNormalizer,
    cfg: PPOConfig,
    episodes: int,
    seed: int,
    deterministic: bool = True,
    video_path: str | None = None,
) -> dict:
    """Run episodes with frozen normalisation stats; collect returns and
    motor-control statistics (smoothness, effort, falls)."""
    env = gym.make(cfg.env_id, hardcore=cfg.hardcore, render_mode="rgb_array" if video_path else None)
    agent.eval()
    returns, lengths, falls, reached_end = [], [], [], []
    jerk, effort, saturation, hull_ang = [], [], [], []
    frames = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        prev_a, ep_ret, steps = None, 0.0, 0
        while True:
            x = torch.as_tensor(obs_norm(obs[None]))
            with torch.inference_mode():
                dist = agent.distribution(x)
                a = dist.mean if deterministic else dist.sample()
            a = np.clip(a.numpy()[0], -1.0, 1.0)
            if prev_a is not None:
                jerk.append(np.abs(a - prev_a).mean())
            effort.append(np.abs(a).mean())
            saturation.append((np.abs(a) > 0.95).mean())
            hull_ang.append(abs(float(obs[0])))
            prev_a = a
            obs, r, term, trunc, _ = env.step(a)
            ep_ret += r
            steps += 1
            if video_path and ep == 0:
                frames.append(env.render())
            if term or trunc:
                fell = bool(term and r <= -100)
                returns.append(ep_ret)
                lengths.append(steps)
                falls.append(fell)
                reached_end.append(bool(term and not fell))
                break
    env.close()
    if video_path and frames:
        from dqn_breakout import write_video

        write_video(frames, video_path, fps=50, scale=1)
    return {
        "episodes": episodes,
        "deterministic": deterministic,
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "max_return": float(np.max(returns)),
        "min_return": float(np.min(returns)),
        "mean_length": float(np.mean(lengths)),
        "returns": [float(r) for r in returns],
        "fall_rate": float(np.mean(falls)),
        "success_rate": float(np.mean(reached_end)),
        "action_jerk": float(np.mean(jerk)),  # mean |a_t - a_{t-1}| per joint
        "action_effort": float(np.mean(effort)),  # mean |a| per joint
        "action_saturation": float(np.mean(saturation)),  # share of |a| > 0.95
        "mean_abs_hull_angle": float(np.mean(hull_ang)),
    }


def load_agent(path: str | Path) -> tuple[Agent, ObsNormalizer, PPOConfig]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = PPOConfig(**ckpt["config"])
    agent = Agent(ckpt["obs_dim"], ckpt["act_dim"], cfg.hidden_size)
    agent.load_state_dict(ckpt["agent"])
    norm = ObsNormalizer((ckpt["obs_dim"],), enabled=cfg.norm_obs)
    norm.rms.load_state_dict(ckpt["obs_rms"])
    return agent, norm, cfg


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train(cfg: PPOConfig) -> Path:
    set_seed(cfg.seed)
    configure_torch_threads(cfg.torch_threads)
    device = pick_device(cfg.device)
    run_dir = make_run_dir(cfg.out_dir, cfg.exp_name, cfg.seed)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    save_config(cfg, run_dir, {"algo": "ppo", "device_used": str(device),
                               "batch_size": cfg.batch_size, "minibatch_size": cfg.minibatch_size})

    envs = SimpleVecEnv(cfg.env_id, cfg.num_envs, cfg.hardcore)
    obs_dim, act_dim = envs.obs_dim, envs.act_dim
    agent = Agent(obs_dim, act_dim, cfg.hidden_size).to(device)
    optimizer = torch.optim.Adam(agent.parameters(), lr=cfg.learning_rate, eps=1e-5, foreach=True)
    obs_norm = ObsNormalizer((obs_dim,), enabled=cfg.norm_obs)
    rew_scaler = RewardScaler(cfg.num_envs, cfg.gamma, enabled=cfg.norm_reward)
    rng = np.random.default_rng(cfg.seed)
    clipping = cfg.clip_coef > 0

    T, N = cfg.num_steps, cfg.num_envs
    obs_buf = torch.zeros((T, N, obs_dim), device=device)
    act_buf = torch.zeros((T, N, act_dim), device=device)
    logp_buf = torch.zeros((T, N), device=device)
    rew_buf = torch.zeros((T, N), device=device)
    done_buf = torch.zeros((T, N), device=device)
    val_buf = torch.zeros((T, N), device=device)

    ep_log = CSVLogger(run_dir / "episodes.csv")
    train_log = CSVLogger(run_dir / "train_log.csv")
    num_updates = cfg.total_timesteps // cfg.batch_size
    print(f"[{cfg.exp_name}] device={device} batch={cfg.batch_size} minibatch={cfg.minibatch_size} "
          f"updates={num_updates} clip={'off' if not clipping else cfg.clip_coef} lambda={cfg.gae_lambda} -> {run_dir}")

    def save(path: Path, step: int) -> None:
        torch.save({
            "agent": agent.state_dict(), "obs_rms": obs_norm.rms.state_dict(),
            "config": dataclasses.asdict(cfg), "obs_dim": obs_dim, "act_dim": act_dim, "step": step,
        }, path)

    raw_obs = envs.reset(cfg.seed)
    obs_norm.update(raw_obs)
    next_obs = torch.as_tensor(obs_norm(raw_obs), device=device)
    next_done = torch.zeros(N, device=device)
    ep_ret, ep_len = np.zeros(N), np.zeros(N, dtype=int)
    recent_returns: deque = deque(maxlen=20)
    n_episodes, global_step, nan_skips, next_save = 0, 0, 0, cfg.save_interval
    timer = Timer()
    interrupted = False

    try:
        for update in range(1, num_updates + 1):
            t_update = timer.elapsed()
            lr_now = cfg.learning_rate * (1.0 - (update - 1) / num_updates) if cfg.anneal_lr else cfg.learning_rate
            optimizer.param_groups[0]["lr"] = lr_now

            # ---------------- rollout ----------------
            agent.eval()
            for t in range(T):
                global_step += N
                obs_buf[t], done_buf[t] = next_obs, next_done
                with torch.no_grad():
                    action, logp, _, value = agent.get_action_and_value(next_obs)
                act_buf[t], logp_buf[t], val_buf[t] = action, logp, value

                raw_obs, raw_rew, term, trunc, final_obs = envs.step(np.clip(action.cpu().numpy(), -1.0, 1.0))
                done = term | trunc
                ep_ret += raw_rew
                ep_len += 1
                rew = rew_scaler(raw_rew, done)

                # Time-limit truncation is not a real terminal state: bootstrap
                # with V(s_final) instead of treating the future as worth zero.
                trunc_only = np.where(trunc & ~term)[0]
                if trunc_only.size:
                    with torch.no_grad():
                        v_final = agent.get_value(torch.as_tensor(obs_norm(final_obs[trunc_only]), device=device))
                    rew[trunc_only] += cfg.gamma * v_final.cpu().numpy()

                rew_buf[t] = torch.as_tensor(rew, device=device)
                obs_norm.update(raw_obs)
                next_obs = torch.as_tensor(obs_norm(raw_obs), device=device)
                next_done = torch.as_tensor(done, dtype=torch.float32, device=device)

                for i in np.where(done)[0]:
                    n_episodes += 1
                    recent_returns.append(ep_ret[i])
                    ep_log.log({
                        "step": global_step, "episode": n_episodes, "return": ep_ret[i], "length": ep_len[i],
                        "fell": int(term[i] and raw_rew[i] <= -100), "env": int(i), "time": timer.elapsed(),
                    })
                    ep_ret[i], ep_len[i] = 0.0, 0

            # ---------------- GAE ----------------
            with torch.no_grad():
                next_value = agent.get_value(next_obs)
                adv_buf = torch.zeros_like(rew_buf)
                last_gae = torch.zeros(N, device=device)
                for t in reversed(range(T)):
                    if t == T - 1:
                        next_nonterminal, next_values = 1.0 - next_done, next_value
                    else:
                        next_nonterminal, next_values = 1.0 - done_buf[t + 1], val_buf[t + 1]
                    delta = rew_buf[t] + cfg.gamma * next_values * next_nonterminal - val_buf[t]
                    last_gae = delta + cfg.gamma * cfg.gae_lambda * next_nonterminal * last_gae
                    adv_buf[t] = last_gae
                ret_buf = adv_buf + val_buf

            b_obs = obs_buf.reshape(-1, obs_dim)
            b_act = act_buf.reshape(-1, act_dim)
            b_logp = logp_buf.reshape(-1)
            b_adv = adv_buf.reshape(-1)
            b_ret = ret_buf.reshape(-1)
            b_val = val_buf.reshape(-1)

            # ---------------- PPO update ----------------
            agent.train()
            stats = {"pg_loss": [], "v_loss": [], "entropy": [], "clipfrac": [], "ratio_dev_frac": [], "kl_mb": []}
            idx = np.arange(cfg.batch_size)
            for _epoch in range(cfg.update_epochs):
                rng.shuffle(idx)
                epoch_kls = []
                for start in range(0, cfg.batch_size, cfg.minibatch_size):
                    mb = idx[start:start + cfg.minibatch_size]
                    _, new_logp, entropy, new_val = agent.get_action_and_value(b_obs[mb], b_act[mb])
                    logratio = new_logp - b_logp[mb]
                    ratio = logratio.exp()
                    with torch.no_grad():
                        kl = ((ratio - 1) - logratio).mean()  # low-variance KL(old||new) estimator
                        epoch_kls.append(kl.item())
                        if clipping:
                            stats["clipfrac"].append(((ratio - 1).abs() > cfg.clip_coef).float().mean().item())
                        # same threshold for every run so clip / no-clip are comparable
                        stats["ratio_dev_frac"].append(((ratio - 1).abs() > 0.2).float().mean().item())

                    mb_adv = b_adv[mb]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                    pg_loss1 = -mb_adv * ratio
                    if clipping:
                        pg_loss2 = -mb_adv * torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef)
                        pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                    else:
                        pg_loss = pg_loss1.mean()  # unclipped surrogate (vanilla importance-sampled PG)

                    if cfg.clip_vloss and clipping:
                        v_clipped = b_val[mb] + torch.clamp(new_val - b_val[mb], -cfg.clip_coef, cfg.clip_coef)
                        v_loss = 0.5 * torch.max((new_val - b_ret[mb]) ** 2, (v_clipped - b_ret[mb]) ** 2).mean()
                    else:
                        v_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()

                    ent = entropy.mean()
                    loss = pg_loss - cfg.ent_coef * ent + cfg.vf_coef * v_loss
                    if not torch.isfinite(loss):
                        nan_skips += 1  # can happen without clipping when ratios explode
                        continue
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
                    optimizer.step()
                    stats["pg_loss"].append(pg_loss.item())
                    stats["v_loss"].append(v_loss.item())
                    stats["entropy"].append(ent.item())
                stats["kl_mb"].extend(epoch_kls)
                if cfg.target_kl > 0 and np.mean(epoch_kls) > cfg.target_kl:
                    break

            # KL between the policy that collected the data and the updated policy,
            # measured on the whole batch: "how far did this update move the policy".
            with torch.no_grad():
                _, post_logp, _, post_val = agent.get_action_and_value(b_obs, b_act)
                post_logratio = post_logp - b_logp
                approx_kl = ((post_logratio.exp() - 1) - post_logratio).mean().item()
                var_y = b_ret.var().item()
                explained_var = float("nan") if var_y == 0 else 1 - (b_ret - b_val).var().item() / var_y

            now = timer.elapsed()
            sps = cfg.batch_size / max(1e-6, now - t_update)
            row = {
                "step": global_step, "update": update, "lr": lr_now,
                "return_mean20": np.mean(recent_returns) if recent_returns else np.nan,
                "approx_kl": approx_kl,
                "approx_kl_minibatch_mean": np.mean(stats["kl_mb"]) if stats["kl_mb"] else np.nan,
                "approx_kl_minibatch_max": np.max(stats["kl_mb"]) if stats["kl_mb"] else np.nan,
                "value_loss": np.mean(stats["v_loss"]) if stats["v_loss"] else np.nan,
                "policy_loss": np.mean(stats["pg_loss"]) if stats["pg_loss"] else np.nan,
                "entropy": np.mean(stats["entropy"]) if stats["entropy"] else np.nan,
                "clipfrac": np.mean(stats["clipfrac"]) if stats["clipfrac"] else 0.0,
                "ratio_dev_frac": np.mean(stats["ratio_dev_frac"]) if stats["ratio_dev_frac"] else np.nan,
                "explained_variance": explained_var,
                "action_std": agent.actor_logstd.exp().mean().item(),
                "episodes": n_episodes, "nan_skips": nan_skips, "sps": sps, "time": now,
            }
            train_log.log(row)
            if update % 10 == 0 or update == num_updates:
                eta = (num_updates - update) * (now / update)
                print(
                    f"[{cfg.exp_name}] step {global_step:>7}/{cfg.total_timesteps} ret20={row['return_mean20']:7.1f} "
                    f"kl={approx_kl:.4f} vloss={row['value_loss']:.3f} ent={row['entropy']:.2f} "
                    f"clipfrac={row['clipfrac']:.3f} sps={sps:.0f} eta={fmt_duration(eta)}",
                    flush=True,
                )
            if cfg.save_interval and global_step >= next_save:
                save(run_dir / "checkpoints" / f"step_{next_save}.pt", global_step)
                next_save += cfg.save_interval
    except KeyboardInterrupt:
        interrupted = True
        print(f"\n[{cfg.exp_name}] interrupted at step {global_step}; saving partial results.")

    save(run_dir / "model.pt", global_step)
    envs.close()
    ep_log.close()
    train_log.close()
    train_time = timer.elapsed()

    eval_result = None
    if cfg.eval_episodes > 0 and not interrupted:
        eval_result = evaluate_ppo(agent, obs_norm, cfg, cfg.eval_episodes, seed=cfg.seed + 10_000)
        with open(run_dir / "eval.json", "w") as fh:
            json.dump(eval_result, fh, indent=2)
        print(f"[{cfg.exp_name}] eval return {eval_result['mean_return']:.1f} +/- {eval_result['std_return']:.1f} "
              f"fall_rate={eval_result['fall_rate']:.0%} jerk={eval_result['action_jerk']:.3f}")
    if not interrupted:
        mark_done(run_dir, {
            "steps": global_step, "episodes": n_episodes, "train_time_s": train_time, "nan_skips": nan_skips,
            "eval_mean_return": eval_result["mean_return"] if eval_result else None,
        })
    print(f"[{cfg.exp_name}] finished in {fmt_duration(train_time)}")
    return run_dir


if __name__ == "__main__":
    train(parse_config(PPOConfig, description=__doc__.split("\n")[0]))
