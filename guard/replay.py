"""Replay recorded policy proposals and sensor inputs, with no simulator or weights."""

import argparse
from pathlib import Path
import numpy as np
from .control import FlightLayer, simulated_peers


def verify(mode):
    with np.load(Path(__file__).parent / "traces" / f"{mode}.npz", allow_pickle=False) as data:
        r = dict(data)
    layer = FlightLayer(
        r["pos"][0], r["goals"], mode=mode, collision_threshold=float(r["threshold"])
    )
    period = round(0.35 / float(r["dt"]))
    room = r["room"]
    steps = len(r["pos"])
    for tick in range(steps):
        pos, vel, reached = r["pos"][tick], r["vel"][tick], r["reached"][tick]
        if tick % period == 0:
            k = tick // period
            layer.observe(pos, r["rays"][k], r["ranges"][k], reached)
        target = layer.waypoint(pos)
        if not np.allclose(target, r["waypoint"][tick], atol=1.0e-8, rtol=0):
            raise AssertionError(f"{mode}: waypoint mismatch at {tick}")
        vertical = np.column_stack((pos[:, 2] - room[0, 2], room[1, 2] - pos[:, 2]))
        command = layer.choose(
            pos, vel, r["actor"][tick], reached, simulated_peers(pos, vel), vertical
        )
        if not np.array_equal(layer.selected, r["selected"][tick]):
            raise AssertionError(
                f"{mode}: choice mismatch at {tick}: {layer.selected} vs {r['selected'][tick]}"
            )
        if not np.allclose(command, r["command"][tick], atol=1.0e-7, rtol=0):
            raise AssertionError(f"{mode}: command mismatch at {tick}")
    print(f"{mode}: matched {steps:,} steps for {len(pos)} drones, {len(r['ranges'])} scans")
    print(
        "Grid arrays (bytes per drone):",
        {
            k: val[0].nbytes
            for k, val in vars(layer.route).items()
            if isinstance(val, np.ndarray) and val.ndim >= 2 and val[0].size == 88**2
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("guard", "filter", "both"), default="both")
    mode = parser.parse_args().mode
    for arm in (("guard", "filter") if mode == "both" else (mode,)):
        verify(arm)
