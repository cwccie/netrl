# netrl

**Gymnasium-compatible RL environments for network optimization.**

[![CI](https://github.com/cwccie/netrl/actions/workflows/ci.yml/badge.svg)](https://github.com/cwccie/netrl/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Problem

Network optimization (traffic engineering, load balancing, routing) is well-suited for RL, but existing environments require heavyweight simulators (ns-3, Mininet) that are hard to install and slow to step. Researchers need fast, configurable environments that follow the Gymnasium standard.

## Solution

netrl provides pure-Python network RL environments with realistic dynamics. No external simulators needed — environments run at thousands of steps per second on CPU.

## Architecture

```
┌───────────────┐     ┌──────────────┐     ┌──────────────┐
│   RL Agent    │────►│  Environment │────►│   Network    │
│  (any algo)   │◄────│  (Gymnasium) │◄────│  Simulation  │
└───────────────┘     └──────────────┘     └──────────────┘
  action: weights      obs: utilizations     shortest-path
  → reward: -max_util  + costs               routing

Environments:
├── TrafficEngineeringEnv  (ECMP weight optimization)
├── LoadBalancingEnv       (server pool distribution)
└── RoutingEnv             (link cost optimization)

Traffic Generators:
├── Uniform    (random src-dst pairs)
├── Gravity    (weighted by node importance)
├── Hotspot    (concentrated on specific nodes)
└── TimeVarying (sinusoidal + noise)
```

## Features

- **3 environments**: traffic engineering, load balancing, routing optimization
- **4 traffic generators**: uniform, gravity, hotspot, time-varying
- **5 reward functions**: max-util, mean-util, congestion, throughput, composite
- **2 topologies**: mesh grid and fat-tree
- **Pure Python** — no ns-3, Mininet, or Docker required
- **Gymnasium-compatible** — works with Stable-Baselines3, CleanRL, RLlib

## Install

```bash
pip install netrl

# With Gymnasium support:
pip install netrl[gymnasium]
```

## Quick Start

```python
from netrl.envs import TrafficEngineeringEnv
import numpy as np

env = TrafficEngineeringEnv(seed=42)
obs, info = env.reset()

for step in range(100):
    action = np.random.uniform(-1, 1, size=env.action_space_shape)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated:
        break

print(f"Final max utilization: {info['max_util']:.3f}")
```

## CLI

```bash
netrl list-envs
netrl random-agent --env traffic-engineering --episodes 5
netrl benchmark --env load-balancing --episodes 100
```

## License

MIT
