"""CLI for netrl."""
from __future__ import annotations
import logging
import numpy as np
import click
from netrl.envs import TrafficEngineeringEnv, LoadBalancingEnv, RoutingEnv


ENVS = {
    "traffic-engineering": TrafficEngineeringEnv,
    "load-balancing": LoadBalancingEnv,
    "routing": RoutingEnv,
}


@click.group()
@click.option("--verbose", "-v", is_flag=True)
def cli(verbose: bool) -> None:
    """netrl — RL environments for network optimization."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(name)s %(levelname)s: %(message)s")


@cli.command("list-envs")
def list_envs() -> None:
    """List available environments."""
    for name, cls in ENVS.items():
        click.echo(f"  {name:25s} {cls.__doc__.strip().split(chr(10))[0] if cls.__doc__ else ''}")


@cli.command("random-agent")
@click.option("--env", "-e", "env_name", default="traffic-engineering", type=click.Choice(list(ENVS.keys())))
@click.option("--episodes", "-n", default=3, help="Number of episodes")
@click.option("--seed", "-s", default=42, type=int)
def random_agent(env_name: str, episodes: int, seed: int) -> None:
    """Run a random agent on an environment."""
    env_cls = ENVS[env_name]
    env = env_cls(seed=seed)
    rng = np.random.default_rng(seed)

    for ep in range(episodes):
        obs, info = env.reset(seed=seed + ep)
        total_reward = 0.0
        steps = 0
        done = False

        while not done:
            action = rng.uniform(-1, 1, size=env.action_space_shape).astype(np.float32)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps += 1
            done = terminated or truncated

        click.echo(f"Episode {ep+1}: steps={steps}, reward={total_reward:.3f}, "
                   f"max_util={info.get('max_util', 'N/A')}")


@cli.command("benchmark")
@click.option("--env", "-e", "env_name", default="traffic-engineering", type=click.Choice(list(ENVS.keys())))
@click.option("--episodes", "-n", default=10)
@click.option("--seed", "-s", default=42, type=int)
def benchmark(env_name: str, episodes: int, seed: int) -> None:
    """Benchmark random agent performance."""
    env_cls = ENVS[env_name]
    env = env_cls(seed=seed)
    rng = np.random.default_rng(seed)
    rewards = []

    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        total = 0.0
        done = False
        while not done:
            action = rng.uniform(-1, 1, size=env.action_space_shape).astype(np.float32)
            obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            done = terminated or truncated
        rewards.append(total)

    click.echo(f"Benchmark: {env_name} ({episodes} episodes)")
    click.echo(f"  Mean reward: {np.mean(rewards):.3f}")
    click.echo(f"  Std reward:  {np.std(rewards):.3f}")
    click.echo(f"  Min reward:  {np.min(rewards):.3f}")
    click.echo(f"  Max reward:  {np.max(rewards):.3f}")
