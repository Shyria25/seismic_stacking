"""Test the trade-off between noise suppression and reflection fidelity."""

import argparse
from pathlib import Path

import numpy as np

from stacking_experiment import (
    ARRIVAL_S,
    COLORS,
    DT_S,
    N_TRIALS,
    POSITIONS_M,
    SELECTIONS,
    gain_db,
    ricker,
    save_figure,
    style_axis,
    write_csv,
)
from stacking_noise_drift import noise_covariance
import matplotlib.pyplot as plt


SEED = 20261205
CORRELATION_LENGTH_M = 15
HALF_WINDOW_SAMPLES = 40
OUTER_DELAYS_MS = np.arange(0, 24.5, 0.5)
EXAMPLE_DELAY_MS = 8.0


def run_experiment(time, clean):
    rng = np.random.default_rng(SEED)
    covariance = noise_covariance(CORRELATION_LENGTH_M, 0.0)
    factor = np.linalg.cholesky(covariance)
    noise = factor @ rng.standard_normal((N_TRIALS, len(POSITIONS_M), len(time)))
    # Use the same noise realizations at every delay, so only alignment changes.
    stacks_noise = {name: noise[:, ix].mean(axis=1) for name, ix in SELECTIONS.items()}
    noise_gains = {
        name: float(gain_db(np.mean(noise[:, ix]**2), np.mean(stacks_noise[name]**2)))
        for name, ix in SELECTIONS.items()
    }
    theory_noise = {name: covariance[np.ix_(ix, ix)].mean() for name, ix in SELECTIONS.items()}
    relative_distance = abs(POSITIONS_M - POSITIONS_M.mean())
    delay_profile = (relative_distance / relative_distance.max()) ** 2
    clean_power = np.mean(clean**2)
    summary = []
    waveforms = []
    for outer_delay in OUTER_DELAYS_MS:
        delays_s = outer_delay * 1e-3 * delay_profile
        # Evaluate the analytical wavelet at delayed times to avoid sample rounding.
        signals = ricker(time[None, :] - delays_s[:, None])
        signal_stacks = {name: signals[ix].mean(axis=0) for name, ix in SELECTIONS.items()}
        trial_errors = {
            name: np.mean((signal_stack - clean + stacks_noise[name])**2, axis=1)
            for name, signal_stack in signal_stacks.items()
        }
        difference = trial_errors["spaced"] - trial_errors["adjacent"]
        for name, signal_stack in signal_stacks.items():
            signal_error = np.mean((signal_stack - clean)**2)
            summary.append({
                "outer_delay_ms": outer_delay,
                "selection": name,
                "trial_count": N_TRIALS,
                "noise_gain_db": noise_gains[name],
                "reflection_peak_retained": np.max(np.abs(signal_stack)) / np.max(np.abs(clean)),
                "reflection_nrmse": np.sqrt(signal_error / clean_power),
                "total_nrmse_theory": np.sqrt((signal_error + theory_noise[name]) / clean_power),
                "total_nrmse_simulated": np.sqrt(trial_errors[name].mean() / clean_power),
                "lower_total_error_fraction": np.mean(difference < 0 if name == "spaced" else difference > 0),
            })
        if outer_delay == EXAMPLE_DELAY_MS:
            for i, sample in enumerate(time):
                waveforms.append({
                    "time_s": sample,
                    "clean": clean[i],
                    "adjacent_signal_only": signal_stacks["adjacent"][i],
                    "spaced_signal_only": signal_stacks["spaced"][i],
                })
    return summary, waveforms


def ranking_crossover(rows):
    adjacent = [r["total_nrmse_theory"] for r in rows if r["selection"] == "adjacent"]
    spaced = [r["total_nrmse_theory"] for r in rows if r["selection"] == "spaced"]
    difference = np.asarray(spaced) - np.asarray(adjacent)
    crossings = np.flatnonzero((difference[:-1] < 0) & (difference[1:] >= 0))
    if len(crossings) == 0:
        raise ValueError("Configured delay grid does not bracket a reversal")
    left = crossings[0]
    x0, x1 = OUTER_DELAYS_MS[left:left + 2]
    y0, y1 = difference[left:left + 2]
    return x0 - y0 * (x1 - x0) / (y1 - y0)


def plot_tradeoff(rows, crossing, output):
    fig, (noise, peak, error) = plt.subplots(1, 3, figsize=(13.0, 4.1), layout="constrained")
    for name, color in COLORS.items():
        group = [r for r in rows if r["selection"] == name]
        noise.plot(OUTER_DELAYS_MS, [r["noise_gain_db"] for r in group],
                   color=color, label=name.capitalize())
        peak.plot(OUTER_DELAYS_MS, [100 * r["reflection_peak_retained"] for r in group], color=color)
        error.plot(OUTER_DELAYS_MS, [100 * r["total_nrmse_theory"] for r in group], color=color)
        error.scatter(OUTER_DELAYS_MS[::4], [100 * r["total_nrmse_simulated"] for r in group[::4]],
                      facecolor="white", edgecolor=color, s=19, zorder=3)
    noise.set(title="Noise suppression", ylabel="Noise reduction (dB)", ylim=(0, 13))
    noise.legend(frameon=False, loc="lower left")
    peak.set(title="Reflection peak", ylabel="Original peak retained (%)", ylim=(35, 105))
    error.set(title="Error against the clean reflection", ylabel="Total normalized RMS error (%)",
              ylim=(0, 100))
    error.axvline(crossing, color="#687a87", linestyle="--", linewidth=1)
    adjacent_rmse = [r["total_nrmse_theory"] for r in rows if r["selection"] == "adjacent"]
    crossing_percent = 100 * np.interp(crossing, OUTER_DELAYS_MS, adjacent_rmse)
    error.annotate(f"Equal at {crossing:.2f} ms", (crossing, crossing_percent),
                   xytext=(16, -17), textcoords="offset points", fontsize=8)
    error.text(23, 5, "Open circles: simulation", ha="right", fontsize=8, color="#526775")
    for axis in (noise, peak, error):
        axis.set(xlabel="Maximum outer-trace delay (ms)", xlim=(0, 24))
        style_axis(axis)
    fig.suptitle("More noise reduction can come with a larger reflection error", fontsize=13)
    save_figure(fig, output, "01_alignment_tradeoff.png")


def plot_waveforms(waveforms, output):
    fig, axis = plt.subplots(figsize=(8.5, 3.8), layout="constrained")
    time_ms = [(r["time_s"] - ARRIVAL_S) * 1000 for r in waveforms]
    axis.plot(time_ms, [r["clean"] for r in waveforms], color="#6D7881", linewidth=2.2,
              label="Clean aligned reflection")
    for name, color in COLORS.items():
        axis.plot(time_ms, [r[f"{name}_signal_only"] for r in waveforms], color=color,
                  linewidth=1.6, label=f"{name.capitalize()} stack")
    axis.set(title=f"Reflection before adding noise, {EXAMPLE_DELAY_MS:g} ms maximum delay",
             xlabel="Time relative to reference arrival (ms)", ylabel="Amplitude")
    axis.legend(frameon=False, loc="upper right")
    style_axis(axis)
    save_figure(fig, output, "02_reflection_distortion.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_output = Path(__file__).resolve().parent / "results" / "alignment"
    parser.add_argument("--output-dir", type=Path, default=default_output)
    output = parser.parse_args().output_dir
    output.mkdir(parents=True, exist_ok=True)

    time = ARRIVAL_S + np.arange(-HALF_WINDOW_SAMPLES, HALF_WINDOW_SAMPLES + 1) * DT_S
    summary, waveforms = run_experiment(time, ricker(time))
    crossover = ranking_crossover(summary)
    write_csv(output / "alignment_summary.csv", summary)
    write_csv(output / "alignment_waveforms.csv", waveforms)
    plt.rcParams.update({"font.size": 10, "axes.titleweight": "bold", "axes.titlesize": 11,
                         "text.color": "#183140", "axes.labelcolor": "#183140",
                         "axes.edgecolor": "#8798a3"})
    plot_tradeoff(summary, crossover, output)
    plot_waveforms(waveforms, output)

    for row in summary:
        if row["outer_delay_ms"] in (0, EXAMPLE_DELAY_MS):
            print(f"{row['outer_delay_ms']:>4.1f} ms | {row['selection']:<8} "
                  f"| noise gain {row['noise_gain_db']:.2f} dB "
                  f"| peak retained {row['reflection_peak_retained']:.1%} "
                  f"| total NRMSE {row['total_nrmse_simulated']:.1%}")
    print(f"Equal theoretical total NRMSE at about {crossover:.2f} ms in this model.")
    print(f"Results: {output.resolve()}")


if __name__ == "__main__":
    main()
