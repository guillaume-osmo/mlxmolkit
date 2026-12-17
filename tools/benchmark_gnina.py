"""Compare warmed CrossDock inference paths on device-resident synthetic grids."""

import argparse
import statistics
import time

import mlx.core as mx
import numpy as np

from mlxmolkit.gnina import CrossDock2018


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights")
    args = parser.parse_args()
    model = CrossDock2018(args.weights)
    print("batch reference_ms metal_ms grids_per_second speedup")
    for n in (1, 4, 8, 16, 32, 64):
        x = mx.random.uniform(shape=(n, 28, 48, 48, 48), key=mx.random.key(n))
        x = mx.maximum(x - 0.99, 0) * 100
        mx.eval(x)
        for _ in range(3):
            baseline = model(x, metal=False)
            optimized = model(x)
            mx.eval(baseline, optimized)
        for a, b in zip(baseline, optimized, strict=True):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
        timings = [[], []]
        for i in range(40):
            for mode in (i % 2, 1 - i % 2):
                start = time.perf_counter()
                mx.eval(model(x, metal=bool(mode)))
                timings[mode].append(time.perf_counter() - start)
        ref, fast = map(statistics.median, timings)
        print(
            n,
            round(ref * 1000, 3),
            round(fast * 1000, 3),
            round(n / fast),
            round(ref / fast, 3),
        )


if __name__ == "__main__":
    main()
