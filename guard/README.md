# Guard integration guide

[Project overview](../README.md) · [Routing](routing.py) · [Motion selection](control.py) · [Controller replay](replay.py) · [Experiment data](evidence/README.md)

## Replay the controller

Run from the repository root in a dedicated environment. We validated the pinned dependencies with Python 3.12 on Linux. The first run compiles the numerical kernels with Numba.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r guard/requirements.txt
python -m unittest guard.test_control
python -m guard.replay
```

On Windows, activate the environment using `.venv\Scripts\Activate.ps1` in PowerShell. Use `python -m guard.replay --mode guard` to check only Guard.

The two [traces](traces/) come from separate 60-second Layered actor flights on the open zigzag, seed 91342. Each contains eight drones, 172 scans and 6,001 controller steps. Each mode has its own recorded inputs because changing a command also changes later observations.

The replay rebuilds the grid from empty state, checks each waypoint, feeds the recorded policy proposal to the selector and verifies the chosen candidate and velocity. Candidate indices must match exactly. Absolute tolerances are 1e-8 m for waypoints and 1e-7 m/s for commands. A successful run prints a match count for each mode.

**Scope.** This release provides the local flight layer, Filter, recorded proposals, the offline viewer and per-flight counts. Replaying the controller uses recorded states. Running the complete closed-loop benchmark additionally requires the original policy installations, weights, adapter implementations and experiment runner. These are outside this package.

## One control step

Use a fresh `FlightLayer` per episode. The short example uses a single drone with a clear scan and a sample policy proposal. Replace `actor` with the output of your own frozen policy adapter.

```python
import numpy as np
from guard import FlightLayer, Peers

pos = np.array([[0., 0., 1.]])
vel = np.zeros_like(pos)
goals = np.array([[2., 0., 1.]])
reached = np.array([False])
layer = FlightLayer(pos, goals, collision_threshold=0.09192388155425119)

angles = np.arange(60) * (2 * np.pi / 60)
rays = np.stack((np.cos(angles), np.sin(angles)), axis=1)[None]
layer.observe(pos, rays, np.full((1, 60), 3.2), reached)

target = layer.waypoint(pos)
actor = np.array([[1., 0., 0.]])
peers = Peers(np.empty((1, 0, 3)), np.empty((1, 0, 3)), np.empty((1, 0), dtype=bool))
command = layer.choose(pos, vel, actor, reached, peers, np.array([[1., 9.]]))
print(target, command, layer.selected)
```

Use `mode="filter"` in the constructor for the comparison baseline. Base bypasses the layer and gives the adapter the final goal. In all conditions the caller handles position hold after arrival.

### Interface

Each row belongs to one drone. Use floating-point arrays in a common Cartesian frame, metres and seconds. `N` can be one, and `K` can be zero. The layer does not share a grid across rows.

| Input | Shape | Meaning |
|---|---|---|
| `pos`, `goals`, `vel` | N × 3 | Position, goal and current velocity |
| `rays`, `ranges` | N × 60 × 2, N × 60 | Horizontal unit bearings and distances, 3.2 m for no return |
| `reached` | N | Boolean arrival mask maintained by the caller |
| `actor` | N × 3 | Policy proposal converted to XYZ velocity |
| `Peers.position`, `Peers.velocity` | N × K × 3 | Observed neighbors in the same world frame |
| `Peers.visible` | N × K | Boolean mask excluding self and padded rows |
| `vertical_ranges` | N × 2 | Distances down and up to the vertical bounds |
| `collision_threshold` | scalar | Center-to-center contact distance from the simulator |

In the recorded runs, call `observe` every 0.35 s, starting at time zero. At every 0.01 s control step, call `waypoint`, obtain the adapted policy proposal, then call `choose`. Feed the resulting velocity to the low-level controller. Store sensor endpoints at their **observation pose** so the latest scan remains spatially aligned between updates.

The simulator helper `simulated_peers` constructs an all-pairs observation batch before visibility filtering. It ignores occlusion and has quadratic pair count. A local implementation can pass a bounded list of observed peers directly. The selector considers up to eight visible neighbors within 2.5 m.

## Policy adapters

The same routing and velocity checks surround each policy. Connecting a new policy requires specifying its observation geometry, frame, units, action scaling, recurrent state and update rate. The examples describe the ports used in the study.

| Policy | Encode observations and target | Decode action |
|---|---|---|
| [NavRL Python](https://doi.org/10.1109/LRA.2025.3546069) | Heading-frame target, velocity, lidar and peers | Horizontal control and separate altitude tracking |
| NavRL 3D | Same weights, with vertical offsets and velocities | Rescaled spatial command, direct flight with clear lidar and peer inputs |
| [GCBF+](https://doi.org/10.1109/TRO.2025.3530348) | Drone, goal, obstacle and neighbor graph | Clip and scale translational components for Crazyflie |
| [Layered actor](https://www.roboticsproceedings.org/rss21/p094.pdf) | Planar state, waypoint and graph adjacency | Convert planar acceleration to velocity and track altitude |
| [GenNav](https://arxiv.org/abs/2610.08306) | Spherical range image, local target and recurrent state | Bound the command, update heading and rotate into world coordinates |
| [DRL-Nav](https://doi.org/10.1109/ICRA.2018.8461113) | Scan history, heading, peers and local target | Integrate turn rate, project forward speed and track altitude |

DRL-Nav uses a [retrained checkpoint](https://doi.org/10.1109/IROS60139.2025.11246312) and can use static route guidance. Guard receives no global obstacle map. A policy that outputs motor thrusts directly would need a separate velocity interface.

## Why check the segments?

<img src="assets/Guard-decision.svg" width="100%" alt="At a corner, both sampled positions clear the margin but the segment between them almost touches a measured obstacle.">

At 7.10 s in a GCBF+ flight, two consecutive forecast samples were 13.9 and 15.9 cm from the nearest returns. Both exceeded the 12 cm margin. The path between them passed within **2.4 mm** of one return. The alternative selected by Guard cleared the nearest return by **56.1 cm** in the horizontal projection. Open **Inspect a decision** in [the viewer](Guard.html) to vary the available returns.

The selector first scores progress, deviation from the proposal, peer gaps and grid clearance. It keeps an adequate, useful proposal. If the latest scan exposes a tighter gap than both the grid estimate and the required margin, Guard checks alternatives. A switch must improve the combined clearance while preserving peer and grid clearances up to their respective margins. These short forecasts cannot certify collision avoidance.

## State and compute

| Persistent grid array | Data type | Elements per drone | Bytes per drone |
|---|---|---:|---:|
| Signed scan evidence | int8 | 7,744 | 7,744 |
| Decaying visit counts for fallback selection | float32 | 7,744 | 30,976 |
| Distance to nearest occupied cell | float64 | 7,744 | 61,952 |
| **Total** | | **23,232** | **100,672** |

Each map has 88 × 88 cells and spans 19.36 × 19.36 m, centered halfway between start and goal. The grid arrays occupy about 98.3 KiB per drone or 3.07 MiB for 32 drones. Filter uses the same byte count for occupancy, predecessor indices and clearance. Temporary graph storage, neighbor arrays, recent returns, interpreter overhead and pretrained weights are additional. These figures describe array storage, not minimum hardware requirements.

At each scan the planner uses an eight-connected grid, blocks diagonal cuts through occupied corners and runs Dijkstra's algorithm. Guard penalizes unknown and narrow cells. New observations can reopen a blocked cell. The visit counts only break preferences in the local fallback when the route has no next step.

At each control step the candidate bank contains the policy proposal, two slower versions, stop, a blend, two reference speeds, four turns and two vertical adjustments. Each path has seven future samples over 0.90 s. The fresh-return check examines up to 13 × 7 × 60 segment–return pairs per drone. Near a clear goal, a bounded proportional velocity replaces the proposal and reference before selection. All settings remain fixed across the adapters.
