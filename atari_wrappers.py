"""Atari Breakout environment construction with the standard DQN preprocessing.

Pipeline (innermost -> outermost):

    ALE/Breakout-v5 (frameskip=1, 4-action minimal set, sticky actions p=0.25)
      -> AtariPreprocessing        30 random no-ops at reset, frame-skip 4 with
                                   max-pooling over the last 2 frames, grayscale,
                                   resize to 84x84
      -> RecordEpisodeStatistics   true game score (all 5 lives, unclipped),
                                   length in agent steps
      -> EpisodicLifeEnv          losing a life ends the *learning* episode
      -> FireResetEnv              press FIRE to launch the ball after a reset
      -> ClipRewardEnv             reward -> sign(reward) in {-1, 0, +1}
      -> FrameStackObservation     stack the last 4 frames  -> obs (4, 84, 84) uint8

Because RecordEpisodeStatistics sits *inside* the life/clip wrappers,
`info["episode"]["r"]` is the real Breakout score for a full game, which is what
we report as the episodic return.
"""

from __future__ import annotations

import ale_py
import gymnasium as gym
import numpy as np

gym.register_envs(ale_py)


class EpisodicLifeEnv(gym.Wrapper):
    """Signal `terminated=True` on every life loss, but only truly reset the game
    when all lives are gone. This gives the agent a much denser "dying is bad"
    signal (Mnih et al., 2015)."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.lives = 0
        self.was_real_done = True

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.was_real_done = terminated or truncated
        lives = self.env.unwrapped.ale.lives()
        if 0 < lives < self.lives:
            terminated = True
        self.lives = lives
        return obs, reward, terminated, truncated, info

    def reset(self, **kwargs):
        if self.was_real_done:
            obs, info = self.env.reset(**kwargs)
        else:
            # Life lost but game not over: take a no-op step to continue the game.
            obs, _, terminated, truncated, info = self.env.step(0)
            if terminated or truncated:
                obs, info = self.env.reset(**kwargs)
        self.lives = self.env.unwrapped.ale.lives()
        return obs, info


class FireResetEnv(gym.Wrapper):
    """Breakout waits for FIRE before serving the ball. Pressing it on reset
    avoids the agent wasting thousands of early steps learning to serve."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        meanings = env.unwrapped.get_action_meanings()
        assert meanings[1] == "FIRE" and len(meanings) >= 3, meanings

    def reset(self, **kwargs):
        self.env.reset(**kwargs)
        obs, _, terminated, truncated, info = self.env.step(1)
        if terminated or truncated:
            self.env.reset(**kwargs)
        obs, _, terminated, truncated, info = self.env.step(2)
        if terminated or truncated:
            obs, info = self.env.reset(**kwargs)
        return obs, info


class ClipRewardEnv(gym.RewardWrapper):
    """Clip rewards to {-1, 0, +1} so the same learning rate works across bricks
    worth 1, 4 or 7 points (and across Atari games in general)."""

    def reward(self, reward):
        return float(np.sign(reward))


def make_breakout_env(
    env_id: str = "ALE/Breakout-v5",
    seed: int | None = None,
    sticky_action_prob: float = 0.25,
    frame_stack: int = 4,
    render_mode: str | None = None,
    clip_reward: bool = True,
) -> gym.Env:
    env = gym.make(
        env_id,
        frameskip=1,  # AtariPreprocessing does the skipping (with max-pooling)
        repeat_action_probability=sticky_action_prob,
        full_action_space=False,  # NOOP, FIRE, RIGHT, LEFT
        render_mode=render_mode,
    )
    env = gym.wrappers.AtariPreprocessing(
        env,
        noop_max=30,
        frame_skip=4,
        screen_size=84,
        terminal_on_life_loss=False,
        grayscale_obs=True,
        scale_obs=False,
    )
    # Placed after frame-skipping so episode length is counted in agent steps;
    # rewards here are still the raw (unclipped) game score.
    env = gym.wrappers.RecordEpisodeStatistics(env)
    env = EpisodicLifeEnv(env)
    env = FireResetEnv(env)
    if clip_reward:
        env = ClipRewardEnv(env)
    env = gym.wrappers.FrameStackObservation(env, stack_size=frame_stack)
    if seed is not None:
        env.action_space.seed(seed)
    return env
