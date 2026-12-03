"""Measure how averaging independent traces reduces noise power."""

import numpy as np


def main() -> None:
    rng = np.random.default_rng(42)
    trace_counts = (1, 4, 16)
    n_samples = 4096
    noise = rng.normal(loc=0.0, scale=1.0, size=(max(trace_counts), n_samples))

    print(f"{'Traces':>6} {'Measured ratio':>15} {'Expected 1/N':>14} {'Gain (dB)':>10}")
    for n_traces in trace_counts:
        traces = noise[:n_traces]
        # Average across traces while keeping one result per time sample.
        stacked = traces.mean(axis=0)
        input_power = np.mean(traces**2)
        stacked_power = np.mean(stacked**2)
        power_ratio = stacked_power / input_power
        gain_db = -10 * np.log10(power_ratio)
        print(f"{n_traces:>6} {power_ratio:>15.6f} {1 / n_traces:>14.6f} {gain_db:>10.2f}")


if __name__ == "__main__":
    main()
