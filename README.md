# Assignment 2: DQN vs. PPO on Advanced Environments

CSE 482 Reinforcement Learning, IBA Karachi, Fall 2026.

* **Part 1:** Deep Q-Network on Atari **Breakout** (`ALE/Breakout-v5`), with target-network and exploration-schedule ablations.
* **Part 2:** Proximal Policy Optimization on **BipedalWalker-v3**, with clip-range and GAE-λ ablations.
* **Part 3:** Figures, summary tables and behavioural statistics for the comparative report.

Both algorithms are implemented from scratch in PyTorch (CleanRL-style single files), not with
Stable-Baselines3. That keeps every mechanism the assignment asks about visible in the code, and it
makes it possible to log diagnostics that libraries don't expose, such as the average max-Q on a
fixed probe set of states.

## Files

| File | What it does |
|---|---|
| `dqn_breakout.py` | DQN agent, training loop, diagnostics, evaluation (Part 1) |
| `replay_buffer.py` | Memory-efficient experience replay. It stores one 84×84 frame per step and rebuilds the 4-frame stacks at sample time, using about 0.7 GB instead of about 5.6 GB for 100k transitions |
| `atari_wrappers.py` | Breakout preprocessing: no-op reset, frame-skip 4 + max-pool, grayscale 84×84, episodic life, FIRE on reset, reward clipping, 4-frame stack |
| `ppo_bipedal.py` | Continuous-action PPO: clipped surrogate, GAE, obs/reward normalisation, truncation bootstrapping, diagnostics, evaluation (Part 2) |
| `experiments.py` | Registry of the baseline and every ablation, and a resumable runner |
| `evaluate.py` | Re-evaluates saved models, records MP4 videos and computes behavioural statistics |
| `plot_results.py` | Builds the report figures and `results/summary.{csv,md}` |
| `common.py` | Seeding, CSV logging, config to CLI, running mean/std |
| `colab_run_experiments.ipynb` | Runs the whole suite on a free Colab GPU |
| `tests/` | Replay-buffer correctness test and end-to-end smoke tests |

## Setup

```bash
python -m venv .venv            # Python 3.10-3.12
.venv\Scripts\activate          # Windows  (source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
python -m pytest tests -q       # ~2 min: buffer correctness + tiny end-to-end runs
```

## Running the experiments

```bash
python experiments.py list                       # every experiment and its overrides
python experiments.py run --suite ppo --jobs 2   # 6 PPO runs, two at a time
python experiments.py run --suite dqn --set device=cuda   # 5 DQN runs (use a GPU)
python evaluate.py runs/*_s1 --video             # final policies -> eval json + videos/
python plot_results.py                           # figures + summary table -> results/
```

The runner skips any run that already has a `DONE` marker, so you can stop it and start it again
later. Every training script can also be run on its own, and `--help` lists all the
hyperparameters:

```bash
python dqn_breakout.py --exp-name my_run --target-update-freq 5000 --eps-decay-steps 200000
python ppo_bipedal.py  --exp-name my_run --clip-coef 0 --gae-lambda 0.99
```

### Compute

Measured on the development laptop (i5-6300U, 2 cores, no GPU):

| | Throughput | One 500k-step run |
|---|---|---|
| PPO, BipedalWalker (CPU) | ~350 steps/s | ~25 min (two runs in parallel with `--jobs 2`) |
| DQN, Breakout (CPU) | ~26 steps/s | ~5 h, too slow |
| DQN, Breakout (Colab T4 GPU) | GPU, see notebook | ~20-40 min |

The DQN cost is dominated by the ~120k convolutional gradient updates per run, so the DQN suite is
meant to run on a GPU. To run it on Colab:

1. Upload `RL_A2.zip` (the code, built from this folder) to My Drive.
2. Open `colab_run_experiments.ipynb` in Colab and select a T4 GPU.
3. Choose *Run all*.

The notebook trains the 5 DQN runs, evaluates them, records videos and downloads
`dqn_results.zip`. Unzip that into this folder so `runs/dqn_*` sits next to the PPO runs, then run
`python plot_results.py`.

## Experiments

### Part 1: DQN (5 runs, 500k agent steps each = 2M frames)

Baseline hyperparameters (`DQNConfig` defaults): Nature-CNN, Adam lr 1e-4, replay 100k, batch 32,
γ 0.99, Huber loss, grad-clip 10, 1 update every 4 steps, learning starts at 20k, sticky actions
p=0.25 (v5 default), 4-action minimal set.

| Run | Target network | ε schedule |
|---|---|---|
| `dqn_baseline` | hard copy every **1,000** steps | linear 1.0 → 0.01 over **100k** |
| `dqn_target_fast` | every **100** steps (≈25 updates, close to no target net) | baseline |
| `dqn_target_slow` | every **10,000** steps (Nature DQN) | baseline |
| `dqn_eps_aggressive` | baseline | **exponential**, reaches 0.01 at **50k** (ε≈0.16 when learning starts) |
| `dqn_eps_slow` | baseline | linear over **250k** (half the budget) |

Logged in `train_log.csv` every 1k steps: TD loss, mean Q(s,a) on the training batch, mean TD
target, **average max-Q on 512 fixed probe states** (the Q-value-over-time curve from Mnih et al.
2015, Fig. 2), gradient norm, ε and SPS. `episodes.csv` holds the true full-game score for every game
(all five lives, unclipped).

### Part 2: PPO (6 runs, 500k env steps each)

Baseline (`PPOConfig` defaults): 8 envs × 256 steps = 2048 per update, 10 epochs, 32 minibatches,
Adam lr 3e-4 annealed, γ 0.99, **clip ε 0.2**, **GAE λ 0.95**, 64-64 tanh MLPs, state-independent
log-std, observation normalisation, reward scaling, value bootstrapping on the 1600-step time limit.

| Run | Change |
|---|---|
| `ppo_baseline` | none |
| `ppo_clip_tight` | clip ε = **0.1** |
| `ppo_clip_loose` | clip ε = **0.4** |
| `ppo_clip_none` | clipping **disabled** (plain importance-sampled surrogate) |
| `ppo_gae_high` | λ = **0.99** (long-horizon credit assignment) |
| `ppo_gae_low` | λ = **0.90** (short-horizon, low variance) |

Value-loss clipping is off in every run, so the clip ablation changes only the policy objective.
Logged per update in `train_log.csv`: approximate KL between the pre- and post-update policy
(full batch), value loss, policy entropy, clip fraction, share of ratios outside [0.8, 1.2]
(comparable across clip settings), explained variance, action std and SPS. Per-episode reward and
whether the walker fell are in `episodes.csv`.

### Behavioural statistics (for Part 3)

`evaluate.py` and the automatic final evaluation record:

* **DQN:** action frequencies, action-switch rate, LEFT↔RIGHT reversal rate.
* **PPO:** action jerk `mean|a_t − a_{t−1}|`, effort `mean|a|`, share of saturated actions, fall
  rate, success rate, hull-angle wobble.

## Assignment checklist

| Requirement | Where |
|---|---|
| DQN with experience replay | `replay_buffer.py`, used in `dqn_breakout.py:train` |
| Periodically updated target network | `dqn_breakout.py`: hard copy every `target_update_freq` steps (or Polyak `tau`) |
| ≥ 500k timesteps | `total_timesteps = 500_000` default in both configs |
| Preprocessing: grayscale, downsample, frame-stack | `atari_wrappers.py` |
| Ablation: fast vs. slow target update | `dqn_target_fast` / `dqn_target_slow` |
| Ablation: aggressive vs. slow linear ε decay | `dqn_eps_aggressive` / `dqn_eps_slow` |
| Log episodic return, avg Q, TD loss | `episodes.csv`, `train_log.csv` (`probe_max_q`, `q_taken`, `td_loss`) |
| PPO, continuous actions, clipped surrogate, GAE | `ppo_bipedal.py` (Gaussian policy, `clip_coef`, GAE loop) |
| Ablation: tight vs. loose/no clip | `ppo_clip_tight` / `ppo_clip_loose` / `ppo_clip_none` |
| Ablation: λ 0.99 vs. 0.90 | `ppo_gae_high` / `ppo_gae_low` |
| Log episodic reward, approx KL, value loss, entropy | `episodes.csv`, `train_log.csv` |
| Report figures | `plot_results.py` → `results/` |
