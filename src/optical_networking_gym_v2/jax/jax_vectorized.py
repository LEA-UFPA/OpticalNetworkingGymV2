from __future__ import annotations

from typing import Any
import jax
import jax.numpy as jnp
import numpy as np

from .jax_state import JaxEnvParams, JaxEnvState
from .jax_env import StepOutput, jax_reset, jax_step
from .jax_observation import compute_observation, compute_observation_size


@jax.jit
def _batched_reset(keys: jnp.ndarray, params: JaxEnvParams) -> JaxEnvState:
    return jax.vmap(jax_reset, in_axes=(0, None))(keys, params)


@jax.jit
def _batched_step(
    states: JaxEnvState,
    actions: jnp.ndarray,
    params: JaxEnvParams,
) -> StepOutput:
    return jax.vmap(jax_step, in_axes=(0, 0, None))(states, actions, params)


@jax.jit
def _batched_observation(
    states: JaxEnvState,
    params: JaxEnvParams,
) -> jnp.ndarray:
    return jax.vmap(compute_observation, in_axes=(0, None))(states, params)


@jax.jit
def _step_with_autoreset(
    states: JaxEnvState,
    actions: jnp.ndarray,
    reset_keys: jnp.ndarray,
    params: JaxEnvParams,
) -> tuple[StepOutput, JaxEnvState]:
    """
    Executes a batched step across all parallel environments.
    If an environment terminates, its state is seamlessly reset with a fresh key.
    """
    step_out = _batched_step(states, actions, params)
    fresh_states = _batched_reset(reset_keys, params)

    # Conditionally replace terminated environments with freshly reset ones
    term_mask = step_out.terminated

    def _select_leaf(fresh_leaf: jnp.ndarray, next_leaf: jnp.ndarray) -> jnp.ndarray:
        # Expand term_mask to match leaf dimensions: shape (B, 1, 1, ...)
        shape_diff = fresh_leaf.ndim - term_mask.ndim
        expanded_term = term_mask.reshape(term_mask.shape + (1,) * shape_diff)
        return jnp.where(expanded_term, fresh_leaf, next_leaf)

    auto_reset_states = jax.tree.map(_select_leaf, fresh_states, step_out.state)
    return step_out, auto_reset_states


class VectorizedJaxEnv:
    """
    Massively parallel optical network simulation engine on accelerator hardware.
    
    Runs hundreds or thousands of independent optical network environments concurrently
    in SIMT fashion via jax.vmap, eliminating IPC and multiprocessing overhead.
    """

    def __init__(
        self,
        params: JaxEnvParams,
        num_envs: int = 1024,
        seed: int = 42,
        enable_observation: bool = True,
        auto_reset: bool = True,
    ) -> None:
        self.params = params
        self.num_envs = num_envs
        self.auto_reset = auto_reset
        self.enable_observation = enable_observation
        self.obs_dim = compute_observation_size(params, enable_observation=enable_observation)

        self._key = jax.random.PRNGKey(seed)
        self._state: JaxEnvState | None = None

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        """Resets all parallel environments simultaneously."""
        if seed is not None:
            self._key = jax.random.PRNGKey(seed)

        self._key, reset_key = jax.random.split(self._key)
        env_keys = jax.random.split(reset_key, self.num_envs)
        self._state = _batched_reset(env_keys, self.params)

        obs = self._get_obs(self._state)
        info = {
            "mask": np.asarray(self._state.current_mask),
            "steps_completed": np.asarray(self._state.steps_completed),
            "accepted_count": np.asarray(self._state.accepted_count),
        }
        return obs, info

    def step(self, actions: np.ndarray | jnp.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """
        Steps all environments in parallel.
        
        Args:
            actions: integer array of shape (num_envs,)
            
        Returns:
            obs: (num_envs, obs_dim) float32 array
            rewards: (num_envs,) float32 array
            terminated: (num_envs,) boolean array
            truncated: (num_envs,) boolean array
            info: dictionary of batched metrics
        """
        if self._state is None:
            raise RuntimeError("reset() must be called before step()")

        actions_jax = jnp.asarray(actions, dtype=jnp.int32)

        if self.auto_reset:
            self._key, reset_key = jax.random.split(self._key)
            env_reset_keys = jax.random.split(reset_key, self.num_envs)
            step_output, next_state = _step_with_autoreset(
                self._state, actions_jax, env_reset_keys, self.params
            )
            self._state = next_state
        else:
            step_output = _batched_step(self._state, actions_jax, self.params)
            self._state = step_output.state

        obs = self._get_obs(self._state)
        rewards = np.asarray(step_output.reward)
        terminated = np.asarray(step_output.terminated)
        truncated = np.asarray(step_output.truncated)

        info = {
            "mask": np.asarray(self._state.current_mask),
            "status_code": np.asarray(step_output.status_code),
            "steps_completed": np.asarray(self._state.steps_completed),
            "accepted_count": np.asarray(self._state.accepted_count),
            "blocked_resources_count": np.asarray(self._state.blocked_resources_count),
            "blocked_qot_count": np.asarray(self._state.blocked_qot_count),
            "rejected_by_agent_count": np.asarray(self._state.rejected_by_agent_count),
            "blocking_probability": np.asarray(
                1.0 - (self._state.accepted_count / jnp.maximum(self._state.steps_completed, 1))
            ),
        }
        return obs, rewards, terminated, truncated, info

    def _get_obs(self, state: JaxEnvState) -> np.ndarray:
        if not self.enable_observation:
            return np.empty((self.num_envs, 0), dtype=np.float32)
        return np.asarray(_batched_observation(state, self.params), dtype=np.float32)


__all__ = [
    "VectorizedJaxEnv",
    "_batched_observation",
    "_batched_reset",
    "_batched_step",
    "_step_with_autoreset",
]
