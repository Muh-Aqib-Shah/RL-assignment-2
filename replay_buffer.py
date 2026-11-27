"""Memory-efficient experience replay for frame-stacked Atari observations.

A naive buffer stores `obs` and `next_obs` as full (4, 84, 84) stacks, i.e.
8 frames per transition: 100k transitions ~= 5.6 GB. Consecutive stacks share
3 of their 4 frames, so instead we store ONE new 84x84 frame per environment
step and rebuild both stacks at sample time (~0.7 GB for 100k transitions).

Layout of the circular arrays (one slot per stored frame):

    frames[i]   newest frame of the observation at slot i
    actions[i], rewards[i], dones[i]   the transition taken FROM slot i
    valid[i]    slot i starts a real transition (False for the extra
                "final frame" slot written when an episode ends)
    ep_start[i] slot i is the first observation of an episode

A transition at slot i is   obs = frames[i-3 .. i],  next_obs = frames[i-2 .. i+1].
Frames from before the episode start are replaced by the episode's first frame,
which reproduces exactly how gymnasium's FrameStackObservation pads at reset.
`tests/test_replay_buffer.py` checks the reconstruction against a naive buffer
on real Breakout transitions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Batch:
    obs: torch.Tensor  # (B, stack, H, W) uint8
    actions: torch.Tensor  # (B,) int64
    rewards: torch.Tensor  # (B,) float32
    next_obs: torch.Tensor  # (B, stack, H, W) uint8
    dones: torch.Tensor  # (B,) float32, 1.0 if next_obs is terminal (no bootstrap)


class FrameReplayBuffer:
    def __init__(
        self,
        capacity: int,
        frame_shape: tuple[int, int] = (84, 84),
        stack: int = 4,
        device: torch.device | str = "cpu",
        seed: int | None = None,
    ):
        self.capacity = int(capacity)
        self.stack = stack
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)

        self.frames = np.zeros((self.capacity, *frame_shape), dtype=np.uint8)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.dones = np.zeros(self.capacity, dtype=np.float32)
        self.valid = np.zeros(self.capacity, dtype=bool)
        self.ep_start = np.zeros(self.capacity, dtype=bool)

        self.pos = 0  # next slot to write
        self.size = 0  # number of slots written (<= capacity)
        self._new_episode = True
        self._obs_offsets = np.arange(-(stack - 1), 1)  # i-3 .. i
        self._next_offsets = np.arange(-(stack - 2), 2)  # i-2 .. i+1

    # ------------------------------------------------------------------ #
    def __len__(self) -> int:
        return int(self.valid[: self.size].sum())

    def nbytes(self) -> int:
        return sum(a.nbytes for a in (self.frames, self.actions, self.rewards, self.dones, self.valid, self.ep_start))

    def _write(self, frame, action, reward, done, valid, ep_start) -> None:
        p = self.pos
        self.frames[p] = frame
        self.actions[p] = action
        self.rewards[p] = reward
        self.dones[p] = done
        self.valid[p] = valid
        self.ep_start[p] = ep_start
        self.pos = (p + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def add(self, obs, action, reward, next_obs, terminated: bool, truncated: bool) -> None:
        """Store one transition. `obs`/`next_obs` are (stack, H, W) uint8 arrays."""
        self._write(obs[-1], action, reward, float(terminated), True, self._new_episode)
        self._new_episode = False
        if terminated or truncated:
            # Keep the final frame so next_obs can still be rebuilt (needed to
            # bootstrap on time-limit truncation). Not a valid transition start.
            self._write(next_obs[-1], 0, 0.0, 0.0, False, False)
            self._new_episode = True

    # ------------------------------------------------------------------ #
    def _crosses_write_head(self, idx: np.ndarray) -> np.ndarray:
        """A sample window i-(stack-1) .. i+1 must not straddle the boundary
        between the newest slot (pos-1) and the oldest/unwritten slot (pos)."""
        d = (self.pos - idx) % self.capacity
        bad = np.zeros_like(idx, dtype=bool)
        for k in range(-(self.stack - 2), 2):  # pos in {i-2, ..., i+1}
            bad |= d == (k % self.capacity)
        return bad

    def _gather_stacks(self, idx: np.ndarray, offsets: np.ndarray) -> np.ndarray:
        win = (idx[:, None] + offsets[None, :]) % self.capacity  # (B, K)
        starts = self.ep_start[win]  # (B, K)
        k = offsets.size
        has_start = starts.any(axis=1)
        last_start = k - 1 - np.argmax(starts[:, ::-1], axis=1)  # last True position
        last_start = np.where(has_start, last_start, 0)
        positions = np.arange(k)[None, :]
        start_slot = np.take_along_axis(win, last_start[:, None], axis=1)
        src = np.where(positions < last_start[:, None], start_slot, win)
        return self.frames[src]  # (B, K, H, W)

    def sample_indices(self, batch_size: int) -> np.ndarray:
        chosen: list[np.ndarray] = []
        n = 0
        while n < batch_size:
            cand = self.rng.integers(0, self.size, size=2 * batch_size)
            ok = self.valid[cand] & ~self._crosses_write_head(cand)
            cand = cand[ok]
            chosen.append(cand)
            n += cand.size
        return np.concatenate(chosen)[:batch_size]

    def get(self, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Numpy view of transitions at slots `idx` (used by tests and sample())."""
        obs = self._gather_stacks(idx, self._obs_offsets)
        next_obs = self._gather_stacks(idx, self._next_offsets)
        return obs, self.actions[idx], self.rewards[idx], next_obs, self.dones[idx]

    def sample(self, batch_size: int) -> Batch:
        if len(self) == 0:
            raise ValueError("cannot sample from an empty buffer")
        obs, actions, rewards, next_obs, dones = self.get(self.sample_indices(batch_size))
        to = lambda a: torch.from_numpy(a).to(self.device)  # noqa: E731
        return Batch(to(obs), to(actions), to(rewards), to(next_obs), to(dones))
