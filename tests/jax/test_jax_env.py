from __future__ import annotations

import numpy as np
import pytest

from optical_networking_gym_v2 import make_env
from optical_networking_gym_v2.jax import GymnasiumJaxOpticalEnv


def test_make_env_jax_backend():
    env = make_env(scenario="ring4_quickstart", backend="jax")
    assert isinstance(env, GymnasiumJaxOpticalEnv)
    assert env.action_space.n == 145  # (2 * 3 * 24) + 1


def test_reset_and_step_shapes():
    env = make_env(scenario="ring4_quickstart", backend="jax")
    obs, info = env.reset(seed=123)

    assert obs.shape == env.observation_space.shape
    assert obs.shape == (71,)
    assert "mask" in info
    mask = info["mask"]
    assert mask.shape == (145,)
    assert mask[-1] == 1  # Reject is always valid

    # Step valid action
    action = 0
    obs, reward, terminated, truncated, info = env.step(action)
    assert obs.shape == env.observation_space.shape
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert info["status_code"] in (0, 1, 2, 3)


def test_reject_action_yields_status_3():
    env = make_env(scenario="ring4_quickstart", backend="jax")
    env.reset(seed=123)
    reject_act = env.action_space.n - 1

    obs, reward, terminated, truncated, info = env.step(reject_act)
    assert info["status_code"] == 3  # REJECTED_BY_AGENT
    assert reward < 0.0


def test_action_masking_method():
    env = make_env(scenario="ring4_quickstart", backend="jax")
    env.reset(seed=42)
    mask = env.action_masks()
    assert isinstance(mask, np.ndarray)
    assert mask.dtype == np.uint8
    assert mask[-1] == 1


def test_full_episode_completion():
    env = make_env(scenario="ring4_quickstart", backend="jax")
    obs, info = env.reset(seed=999)
    steps = 0
    done = False
    while not done:
        mask = info["mask"]
        valid_actions = np.flatnonzero(mask)
        action = int(valid_actions[0])
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        steps += 1
        if steps > 20:
            break

    assert steps == 8  # episode_length of ring4_quickstart is 8
    assert info["steps_completed"] == 8


def test_nobel_eu_baseline_jax():
    env = make_env(scenario="nobel_eu_baseline", backend="jax")
    obs, info = env.reset(seed=42)
    assert obs.shape == env.observation_space.shape
    assert obs.shape == (1025,)
    assert info["mask"].shape == (5761,)  # (3 * 6 * 320) + 1

    # Step with first valid action
    valid = np.flatnonzero(info["mask"])
    obs, reward, terminated, truncated, info = env.step(int(valid[0]))
    assert info["status_code"] == 0
    assert reward > 0.0
