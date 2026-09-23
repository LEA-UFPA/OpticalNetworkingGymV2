from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from .jax_state import JaxEnvParams, JaxEnvState
from .jax_env import jax_reset, jax_step
from .jax_heuristics import first_fit_policy


@dataclass(frozen=True, slots=True)
class SweepResult:
    """
    Structured results from a GPU-accelerated simulation sweep.
    """
    scenario_name: str
    loads: np.ndarray
    blocking_probabilities: np.ndarray
    mean_blocking: np.ndarray
    std_blocking: np.ndarray
    resource_blocking: np.ndarray
    mean_resource_blocking: np.ndarray
    qot_blocking: np.ndarray
    mean_qot_blocking: np.ndarray
    accepted_counts: np.ndarray
    mean_accepted: np.ndarray
    num_seeds: int
    num_steps: int
    total_steps: int
    elapsed_time_seconds: float
    steps_per_second: float

    def summary_table(self) -> str:
        """Generates a formatted markdown table summarizing sweep performance."""
        lines = [
            f"### Sweep Summary: {self.scenario_name}",
            f"- Total simulated steps: {self.total_steps}",
            f"- Execution time: {self.elapsed_time_seconds:.3f} s ({self.steps_per_second:.0f} steps/s)",
            f"- Seeds per load: {self.num_seeds} | Steps per seed: {self.num_steps}",
            "",
            "| Load (Erlangs) | Mean Pb | Std Pb | Res Block Rate | QoT Block Rate | Mean Accepted |",
            "|---|---|---|---|---|---|",
        ]
        for i, load in enumerate(self.loads):
            lines.append(
                f"| {float(load):6.1f} | {self.mean_blocking[i]:.4f} | {self.std_blocking[i]:.4f} "
                f"| {self.mean_resource_blocking[i]:.4f} | {self.mean_qot_blocking[i]:.4f} "
                f"| {float(self.mean_accepted[i]):.1f} / {self.num_steps} |"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Converts results to a plain dictionary for serialization or plotting."""
        return {
            "scenario_name": self.scenario_name,
            "loads": self.loads.tolist(),
            "blocking_probabilities": self.blocking_probabilities.tolist(),
            "mean_blocking": self.mean_blocking.tolist(),
            "std_blocking": self.std_blocking.tolist(),
            "resource_blocking": self.resource_blocking.tolist(),
            "mean_resource_blocking": self.mean_resource_blocking.tolist(),
            "qot_blocking": self.qot_blocking.tolist(),
            "mean_qot_blocking": self.mean_qot_blocking.tolist(),
            "accepted_counts": self.accepted_counts.tolist(),
            "mean_accepted": self.mean_accepted.tolist(),
            "num_seeds": self.num_seeds,
            "num_steps": self.num_steps,
            "total_steps": self.total_steps,
            "elapsed_time_seconds": self.elapsed_time_seconds,
            "steps_per_second": self.steps_per_second,
        }


def _make_batch_simulator(
    params: JaxEnvParams,
    num_steps: int,
    policy_fn: Callable[..., jnp.ndarray],
):
    """
    Compiles a high-speed batch rollout function using jax.lax.scan + jax.vmap.
    Runs entirely on device with zero host-device synchronization per step.
    """
    is_state_policy = getattr(policy_fn, "_is_state_policy", False)

    @jax.jit
    def _run_batch(keys: jnp.ndarray) -> JaxEnvState:
        def _run_single(seed_key: jnp.ndarray) -> JaxEnvState:
            init_state = jax_reset(seed_key, params)

            def _step_body(state: JaxEnvState, _: None) -> tuple[JaxEnvState, None]:
                policy_key, _ = jax.random.split(state.key)
                if is_state_policy:
                    action = policy_fn(state, params, policy_key)
                else:
                    action = policy_fn(state.current_mask, policy_key)
                step_out = jax_step(state, action, params)
                return step_out.state, None

            final_state, _ = jax.lax.scan(_step_body, init_state, None, length=num_steps)
            return final_state

        return jax.vmap(_run_single)(keys)

    return _run_batch


def simulate_batch(
    params: JaxEnvParams,
    num_seeds: int = 16,
    num_steps: int = 1000,
    policy_fn: Callable[[jnp.ndarray], jnp.ndarray] = first_fit_policy,
    seed: int = 42,
) -> JaxEnvState:
    """
    Simulates a batch of independent seeds in parallel on GPU.

    Args: 
        params: compiled environment parameters
        num_seeds: number of parallel trajectories
        num_steps: steps per trajectory
        policy_fn: policy function mapping mask -> action
        seed: base PRNGKey seed

    Returns:
        JaxEnvState containing final states of all seeds
    """
    runner = _make_batch_simulator(params, num_steps, policy_fn)
    keys = jax.random.split(jax.random.PRNGKey(seed), num_seeds)
    return runner(keys)


def run_load_sweep(
    params: JaxEnvParams,
    loads: Sequence[float],
    num_seeds: int = 16,
    num_steps: int = 1000,
    policy_fn: Callable[[jnp.ndarray], jnp.ndarray] = first_fit_policy,
    base_seed: int = 42,
    scenario_name: str = "simulation",
) -> SweepResult:
    """
    Executes a parametric load sweep across multiple Erlang values.

    Args:
        params: base JaxEnvParams (mean_holding_time will be used to scale arrival rate)
        loads: list or array of traffic loads in Erlangs
        num_seeds: parallel independent seeds per load
        num_steps: requests simulated per seed
        policy_fn: action selection heuristic (default: first_fit_policy)
        base_seed: root PRNG seed
        scenario_name: identifier for report generation

    Returns:
        SweepResult containing full statistical breakdown
    """
    loads_arr = np.asarray(loads, dtype=np.float32)
    num_loads = len(loads_arr)

    blocking_probs = np.zeros((num_loads, num_seeds), dtype=np.float32)
    resource_probs = np.zeros((num_loads, num_seeds), dtype=np.float32)
    qot_probs = np.zeros((num_loads, num_seeds), dtype=np.float32)
    accepted_counts = np.zeros((num_loads, num_seeds), dtype=np.int32)

    import dataclasses

    t0 = time.perf_counter()
    rng = jax.random.PRNGKey(base_seed)

    for i, load in enumerate(loads_arr):
        rng, seed_key = jax.random.split(rng)
        keys = jax.random.split(seed_key, num_seeds)

        # Scale inter-arrival time according to load: lambda = load / holding_time
        iat = float(params.mean_holding_time / max(float(load), 1e-6))
        load_params = dataclasses.replace(
            params,
            mean_inter_arrival_time=iat,
            episode_length=num_steps,
        )

        runner = _make_batch_simulator(load_params, num_steps, policy_fn)
        final_state = runner(keys)
        jax.block_until_ready(final_state.accepted_count)

        acc = np.asarray(final_state.accepted_count)
        res_blk = np.asarray(final_state.blocked_resources_count)
        qot_blk = np.asarray(final_state.blocked_qot_count)
        steps = np.asarray(final_state.steps_completed)

        steps_safe = np.maximum(steps, 1)
        accepted_counts[i] = acc
        blocking_probs[i] = 1.0 - (acc / steps_safe)
        resource_probs[i] = res_blk / steps_safe
        qot_probs[i] = qot_blk / steps_safe

    elapsed = time.perf_counter() - t0
    total_steps = num_loads * num_seeds * num_steps
    steps_per_sec = total_steps / max(elapsed, 1e-6)

    return SweepResult(
        scenario_name=scenario_name,
        loads=loads_arr,
        blocking_probabilities=blocking_probs,
        mean_blocking=np.mean(blocking_probs, axis=1),
        std_blocking=np.std(blocking_probs, axis=1),
        resource_blocking=resource_probs,
        mean_resource_blocking=np.mean(resource_probs, axis=1),
        qot_blocking=qot_probs,
        mean_qot_blocking=np.mean(qot_probs, axis=1),
        accepted_counts=accepted_counts,
        mean_accepted=np.mean(accepted_counts, axis=1),
        num_seeds=num_seeds,
        num_steps=num_steps,
        total_steps=total_steps,
        elapsed_time_seconds=elapsed,
        steps_per_second=steps_per_sec,
    )


def compare_policies(
    params: JaxEnvParams,
    loads: Sequence[float],
    policies: dict[str, Callable[[jnp.ndarray], jnp.ndarray]],
    num_seeds: int = 16,
    num_steps: int = 1000,
    base_seed: int = 42,
    scenario_name: str = "simulation",
) -> dict[str, SweepResult]:
    """
    Runs a comparative load sweep across multiple allocation policies.

    Args:
        params: base JaxEnvParams
        loads: traffic loads in Erlangs
        policies: mapping of policy name to policy callable
        num_seeds: parallel seeds per load
        num_steps: requests per seed
        base_seed: root RNG seed
        scenario_name: scenario identifier

    Returns:
        dict mapping policy name to SweepResult
    """
    results: dict[str, SweepResult] = {}
    for pol_name, pol_fn in policies.items():
        res = run_load_sweep(
            params=params,
            loads=loads,
            num_seeds=num_seeds,
            num_steps=num_steps,
            policy_fn=pol_fn,
            base_seed=base_seed,
            scenario_name=f"{scenario_name} ({pol_name})",
        )
        results[pol_name] = res
    return results


__all__ = [
    "SweepResult",
    "simulate_batch",
    "run_load_sweep",
    "compare_policies",
]
