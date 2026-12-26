# Guard · QuadSwarm RL

**A portable flight layer for pretrained navigation policies**

Guard helps a drone navigate a crowded passage using its own range scans and observations of nearby drones. It gives the frozen policy a local waypoint, then checks the proposed velocity against the latest scan before sending a command to the flight controller. Each drone runs the same algorithm. Guard adds **zero trainable parameters** and requires no messages between drones.

[Watch the narrated demo · 4:56](https://github.com/Vikvins/quad-swarm-rl/raw/refs/heads/master/guard/assets/Guard.mp4) · [English subtitles](guard/assets/Guard.en.srt) · [Download the interactive demo](https://github.com/Vikvins/quad-swarm-rl/raw/refs/heads/master/guard/Guard.html) · [Integration guide](guard/README.md) · [Data and checks](guard/evidence/README.md)

![Eight Layered actor drones on the same open zigzag. Base has zero safe arrivals, Filter has four, and Guard has eight.](guard/assets/flight.gif)

*One recorded QuadSwarm example, open zigzag, Layered actor, seed 91342. Traces end at first wall contact or flight end. Crosses mark contacts. [Static vector figure](guard/assets/Guard-flights.svg)*

## Try it

Open the downloaded `Guard.html` locally in a browser. Everything runs offline.

1. **Compare flights** with the same adapter, layout and starting positions. Follow a drone or switch to the 32-drone flight.
2. **Inspect a decision** and vary how many range returns the drone sees. The browser recomputes the local motion forecast while the recorded flight stays fixed.
3. **Results** shows what changes when individual components are disabled. **Policy adapters** shows how each model connects to the shared layer.

To check the tables from the per-flight counts, use Python 3.10 or newer. This step uses only the standard library.

```bash
git clone https://github.com/Vikvins/quad-swarm-rl.git
cd quad-swarm-rl
python guard/evidence/check.py
```

To run the controller on recorded inputs, follow the [replay instructions](guard/README.md#replay-the-controller). No GPU or external policy weights are needed for either check.

## How Guard works

<img src="guard/assets/Guard-adapters.svg" width="100%" alt="Local scans feed both the route planner and the motion check. A policy-specific adapter sits between the two.">

1. **Plan locally.** Each drone builds a grid from successive scans. Later observations can correct an earlier obstacle estimate. The planner penalizes unexplored space and narrow gaps, then selects a visible waypoint.
2. **Query the policy.** An adapter translates observations and the waypoint into the policy's native inputs. It turns the action into a 3D velocity in the simulator frame. The checkpoint stays fixed.
3. **Check the motion.** Guard forecasts candidate velocities against obstacles and nearby drones. It also tests the segments between forecast samples against fresh range returns. Near a clear goal it reduces speed to help the drone hold position.

| What Guard adds | Per drone |
|---|---|
| Learned weights and training | 0 parameters, no checkpoint or fine-tuning |
| Horizontal scan | 60 beams, up to 3.2 m |
| Local grid | 88 × 88 cells, 0.22 m per cell |
| Persistent grid arrays | 98.3 KiB for evidence, visits and clearance |
| Nearby drones | Up to 8 within 2.5 m |
| Motion forecast | 13 candidate velocities × 7 instants × 3 coordinates over 0.90 s |
| Policy command in and selected command out | 3 velocity components each, in m/s |

The grid figure excludes temporary arrays, the search graph, the pretrained policy and the simulator. [Memory breakdown and interface](guard/README.md#state-and-compute)

## Matched simulation results

**Base** passes the adapted policy's velocity directly to the flight controller. **Filter** is our stronger hand-designed baseline with local routing, persistent obstacle cells and velocity selection. **Guard** uses revisable scan evidence, clearance-weighted routing, a check against recent range returns and terminal braking.

A safe arrival requires staying within 0.30 m of the goal for 0.50 s and avoiding all drone, obstacle and room contacts throughout the 60 s flight. Each entry is the mean percentage of drones meeting both conditions.

| Drones | Matched settings | Base | Filter | Guard | Gain over Base | Gain over Filter |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 144 | 22.2% | 60.9% | **91.6%** | +69.4 pp | +30.6 pp |
| 16 | 48 | 18.0% | 50.4% | **83.1%** | +65.1 pp | +32.7 pp |
| 32 | 48 | 12.0% | 40.2% | **73.2%** | +61.2 pp | +32.9 pp |

The 240 settings give 720 flights. Each triple shares the policy, adapter, layout and start seed. Gains use unrounded rates. Guard beat Filter in **194** settings, tied in **38** and lost in **8**. The layout sets differ across swarm sizes.

### Transfer across policies

Each cell lists safe arrivals (%) in the order Base / Filter / **Guard**. The same Guard settings were used across all adapters.

| Adapter | 8 drones | 16 drones | 32 drones |
|---|---:|---:|---:|
| NavRL Python | 3.6 / 47.9 / **91.7** | 0.8 / 43.0 / **67.2** | 0.0 / 19.5 / **49.6** |
| NavRL 3D | 5.7 / 79.2 / **92.7** | 1.6 / 57.8 / **93.8** | 0.8 / 68.0 / **88.7** |
| GCBF+ | 0.0 / 21.4 / **80.7** | 0.0 / 8.6 / **57.0** | 0.0 / 7.0 / **53.9** |
| Layered actor | 0.5 / 59.9 / **92.2** | 0.0 / 52.3 / **90.6** | 0.4 / 37.1 / **84.8** |
| GenNav | 48.4 / 74.5 / **95.8** | 48.4 / 68.8 / **96.1** | 39.5 / 52.7 / **81.3** |
| DRL-Nav | 75.0 / 82.8 / **96.4** | 57.0 / 71.9 / **93.8** | 31.3 / 57.0 / **80.9** |

These six adapters cover five policy families. Both NavRL variants use the same weights. The numbers describe adapted policies in QuadSwarm. Native tasks, sensors and action spaces differ, and a direct goal command can point through a wall. The [adapter details](guard/README.md#policy-adapters) explain the differences, including static route guidance available to DRL-Nav.

### Component checks

We fixed the configuration and tested two fresh starts on each of four familiar layouts with eight drones. Across 48 settings and six conditions (288 flights), safe arrivals averaged **24.2% with Base**, **50.0% with Filter** and **87.5% with Guard**.

| Change to Guard | Safe arrivals | Drop from full Guard |
|---|---:|---:|
| Clear history before each scan | 18.0% | 69.5 pp |
| Disable the fresh-return check | 78.9% | 8.6 pp |
| Disable terminal braking | 77.1% | 10.4 pp |

Effects vary by policy. The fresh-return check improved the mean for four adapters and reduced it for two. Earlier runs informed adapter selection and 48 settings in the main panel were used during development. The new starts test sensitivity to initialization on familiar layouts. All results are simulated, with peer visibility independent of occlusion.

[Complete table](guard/evidence/Guard-table.csv) · [Paired counts](guard/evidence/paired.csv) · [New starts](guard/evidence/new-starts.csv) · [Layout-level intervals](guard/evidence/contrasts.csv) · [Breakdowns](guard/evidence/by-group.csv)

## Repository guide

| Path | Contents |
|---|---|
| [guard/](guard/) | Guard and Filter, replay code, tests, figures and offline demo |
| [guard/evidence/](guard/evidence/) | Matched flight counts, component comparisons and statistical checks |
| [gym_art/quadrotor_multi/](gym_art/quadrotor_multi/) | QuadSwarm simulation environment |
| [swarm_rl/](swarm_rl/) | Original training and evaluation tools |
| [Earlier experiments](docs/previous-experiments.md) | Priority methods, larger swarms and simulator setup |

This repository builds on [QuadSwarm](https://github.com/Zhehui-Huang/quad-swarm-rl). See the [simulator paper](https://arxiv.org/abs/2306.09537) and the [ICRA navigation paper](https://ieeexplore.ieee.org/document/10611499).
