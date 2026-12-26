# Earlier QuadSwarm experiments

[Guard project](../README.md) · [Original experiment files, checkpoints and commands](https://github.com/Vikvins/quad-swarm-rl/tree/swarm100/experiments)

These studies use a different flight policy, protocol and scene distribution from the Guard evaluation. Their percentages should be compared within each table.

## Priority in corridors

<p align="center">
  <img src="../swarm_rl/gifs/drone-static-priority-flow-hd.gif" alt="Fixed priority" width="30%">
  <img src="../swarm_rl/gifs/drone-priority-channel-flow-hd.gif" alt="Training-time priority exchange" width="30%">
  <img src="../swarm_rl/gifs/drone-central-coordinator-flow-hd.gif" alt="Central coordinator" width="30%">
</p>

- **Static priority** orders conflicting drones by identifier.
- **Priority channel** exchanges ranks with neighbors during training. At inference each drone makes its own yielding decision from local observations.
- **Central coordinator** compares continued flight with either drone yielding. The frozen policy computes motor commands for the yielding drone to hold position.

Each swarm size used eight corridors and three seeds per corridor with a single frozen flight model. Values show the share of drones arriving without collision. [Protocol and episodes](https://github.com/Vikvins/quad-swarm-rl/blob/swarm100/experiments/coordination-followup/scaling-100-300/README.md)

| Mode | 100 drones | 200 drones | 300 drones |
|---|---:|---:|---:|
| No priority | 16.2% | 6.5% | 4.0% |
| Static priority | 23.5% | 12.1% | 8.3% |
| Priority channel | 31.2% | 14.2% | 8.9% |
| Central coordinator | **37.6%** | **20.5%** | **13.4%** |

## Scaling with random obstacles

One checkpoint trained with 100 drones ran on 16 random obstacle scenes with three repetitions per scene and swarm size under nominal sensing. Larger swarms used additional start and goal heights in the same room. Standard deviations are across scene means. [Protocol for 8–300 drones](https://github.com/Vikvins/quad-swarm-rl/blob/swarm100/experiments/scaling-725m/random-obstacles/README.md)

| Drones | Collision-free arrivals | Standard deviation (pp) |
|---:|---:|---:|
| 8 | 97.92% | 4.56 |
| 100 | 91.40% | 3.14 |
| 200 | 84.50% | 2.74 |
| 300 | 79.31% | 3.39 |
| 500 | 76.14% | 2.10 |
| 1,000 | 60.37% | 1.87 |

All drones arrived without collision in 41 of 48 episodes with eight drones and in zero of 48 episodes at each larger size.

## QuadSwarm setup

Use a separate environment for the original simulator. From the repository root, run the following commands.

```bash
conda create -n quad-swarm python=3.11.10
conda activate quad-swarm
python -m pip install -e .
```

Run `bash train.sh` for the single-drone example. To view a saved Sample Factory run, replace the training directory and experiment name below.

```bash
python -m swarm_rl.enjoy \
  --algo=APPO --env=quadrotor_multi \
  --train_dir=PATH_TO_TRAIN_DIR --experiment=EXPERIMENT_NAME \
  --quads_render=True --quads_view_mode=global
```

See the [simulator](../gym_art/quadrotor_multi/), [models](../swarm_rl/models/), [training configurations](../swarm_rl/runs/) and [layout evaluator](../swarm_rl/run_layout_suite.py).
