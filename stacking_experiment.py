"""Run the synthetic seismic stacking experiments and write CSVs and figures."""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


SEED = 20261203
TRACE_COUNTS = (1, 4, 8, 16, 32)
WINDOWS = (8, 32, 256, 1024)
CORRELATION_LENGTHS_M = (15, 60)
N_TRIALS = 240
N_SAMPLES = 1024
NOISE_SD = 0.24
DT_S = 0.002
ARRIVAL_S = 0.8
FREQUENCY_HZ = 25.0
POSITIONS_M = 10 * np.arange(46)
SELECTIONS = {
    "adjacent": np.arange(15, 31),
    "spaced": np.arange(0, 46, 3),
}
COLORS = {"adjacent": "#326389", "spaced": "#A74727"}


def ricker(time):
    phase = (np.pi * FREQUENCY_HZ * (time - ARRIVAL_S)) ** 2
    return (1 - 2 * phase) * np.exp(-phase)


def gain_db(input_noise_power, stacked_noise_power):
    return 10 * np.log10(input_noise_power / stacked_noise_power)


def predicted_gain(covariance, indices):
    selected_covariance = covariance[np.ix_(indices, indices)]
    # Equal weights make summed covariance / N**2 equal to the matrix mean.
    return float(gain_db(np.diag(selected_covariance).mean(), selected_covariance.mean()))


def measured_gain(noise, stacked, clean):
    return float(gain_db(np.mean(noise**2), np.mean((stacked - clean) ** 2)))


def run_baseline(rng, clean):
    rows = []
    independent = rng.normal(0.0, NOISE_SD, (60, max(TRACE_COUNTS), N_SAMPLES))
    shared = rng.normal(0.0, NOISE_SD, (60, 1, N_SAMPLES))
    for rho in (0.0, 0.25, 1.0):
        noise = np.sqrt(rho) * shared + np.sqrt(1 - rho) * independent
        gather = clean + noise
        for count in TRACE_COUNTS:
            stacked = gather[:, :count].mean(axis=1)
            rows.append({
                "rho": rho,
                "trace_count": count,
                "theory_gain_db": float(gain_db(1, rho + (1 - rho) / count)),
                "measured_gain_db": measured_gain(noise[:, :count], stacked, clean),
            })
    return rows


def run_spatial(train_rng, test_rng, clean):
    details = []
    example = None
    separation = np.abs(POSITIONS_M[:, None] - POSITIONS_M)
    for length in CORRELATION_LENGTHS_M:
        covariance = NOISE_SD**2 * np.exp(-separation / length)
        mixing = np.linalg.cholesky(covariance)
        theory = {name: predicted_gain(covariance, ix) for name, ix in SELECTIONS.items()}

        for trial in range(1, N_TRIALS + 1):
            # The training window contains noise only. Test observations use a new draw.
            training = mixing @ train_rng.standard_normal((len(POSITIONS_M), max(WINDOWS)))
            test_noise = mixing @ test_rng.standard_normal((len(POSITIONS_M), N_SAMPLES))
            test_gather = clean + test_noise
            stacks = {name: test_gather[ix].mean(axis=0) for name, ix in SELECTIONS.items()}
            actual = {
                name: measured_gain(test_noise[ix], stacks[name], clean)
                for name, ix in SELECTIONS.items()
            }
            for window in WINDOWS:
                estimated_covariance = np.cov(training[:, :window], rowvar=True)
                for name, indices in SELECTIONS.items():
                    prediction = predicted_gain(estimated_covariance, indices)
                    details.append({
                        "correlation_length_m": length,
                        "trial": trial,
                        "training_samples": window,
                        "selection": name,
                        "theory_gain_db": theory[name],
                        "predicted_gain_db": prediction,
                        "measured_gain_db": actual[name],
                        "prediction_error_db": prediction - actual[name],
                    })
                if length == max(CORRELATION_LENGTHS_M) and trial == 1 and window == max(WINDOWS):
                    example = np.corrcoef(training[:, :window]), stacks
    return details, example


def summarize(details):
    summary = []
    for length in CORRELATION_LENGTHS_M:
        for window in WINDOWS:
            pair = [
                [row for row in details if row["correlation_length_m"] == length
                 and row["training_samples"] == window and row["selection"] == name]
                for name in SELECTIONS
            ]
            adjacent, spaced = pair
            predicted_gap = np.array([
                b["predicted_gain_db"] - a["predicted_gain_db"] for a, b in zip(adjacent, spaced)
            ])
            measured_gap = np.array([
                b["measured_gain_db"] - a["measured_gain_db"] for a, b in zip(adjacent, spaced)
            ])
            summary.append({
                "correlation_length_m": length,
                "training_samples": window,
                "trial_count": len(adjacent),
                "adjacent_measured_db": float(np.mean([r["measured_gain_db"] for r in adjacent])),
                "spaced_measured_db": float(np.mean([r["measured_gain_db"] for r in spaced])),
                "adjacent_mae_db": float(np.mean(np.abs([r["prediction_error_db"] for r in adjacent]))),
                "spaced_mae_db": float(np.mean(np.abs([r["prediction_error_db"] for r in spaced]))),
                "measured_gap_db": float(measured_gap.mean()),
                "gap_mae_db": float(np.abs(predicted_gap - measured_gap).mean()),
                "rank_accuracy": float(np.mean(np.sign(predicted_gap) == np.sign(measured_gap))),
            })
    return summary


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def style_axis(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#dae3ea", linewidth=0.75)
    axis.set_axisbelow(True)


def save_figure(fig, output, name):
    fig.savefig(output / name, dpi=160, facecolor="white")
    plt.close(fig)


def plot_baseline(rows, output):
    fig, axis = plt.subplots(figsize=(8.4, 4.6), layout="constrained")
    for rho, color in [(0.0, "#326389"), (0.25, "#138175"), (1.0, "#A74727")]:
        group = [row for row in rows if row["rho"] == rho]
        axis.plot(TRACE_COUNTS, [r["theory_gain_db"] for r in group],
                  color=color, label=f"Theory, rho = {rho:g}")
        axis.scatter(TRACE_COUNTS, [r["measured_gain_db"] for r in group],
                     facecolor="white", edgecolor=color, zorder=3)
    axis.set(xscale="log", xlabel="Number of stacked traces", ylabel="SNR gain (dB)",
             title="Independent noise averages down; shared noise remains")
    axis.set_xticks(TRACE_COUNTS, labels=TRACE_COUNTS)
    axis.set_xticks([], minor=True)
    axis.legend(frameon=False, title="Open circles: simulation")
    style_axis(axis)
    save_figure(fig, output, "01_baseline_gain.png")


def plot_spatial(summary, example, time, clean, output):
    measured_correlation, stacks = example
    fig, (matrix_axis, result_axis) = plt.subplots(
        1, 2, figsize=(11.3, 4.6), layout="constrained", width_ratios=(1.05, 1.2)
    )
    image = matrix_axis.imshow(measured_correlation, vmin=-0.15, vmax=1, cmap="viridis")
    matrix_axis.set(title="Estimated correlation (60 m model)", xlabel="Trace index",
                    ylabel="Trace index")
    fig.colorbar(image, ax=matrix_axis, label="Correlation", shrink=0.84)
    x = np.arange(len(CORRELATION_LENGTHS_M))
    longest = [r for r in summary if r["training_samples"] == max(WINDOWS)]
    for offset, name in [(-0.19, "adjacent"), (0.19, "spaced")]:
        bars = result_axis.bar(x + offset, [r[f"{name}_measured_db"] for r in longest],
                               width=0.35, label=name.capitalize(), color=COLORS[name])
        result_axis.bar_label(bars, fmt="%.2f", padding=4)
    result_axis.set_xticks(x, labels=[f"{length} m" for length in CORRELATION_LENGTHS_M])
    result_axis.set(title="16 traces per stack", xlabel="Noise correlation length",
                    ylabel="Mean held-out SNR gain (dB)", ylim=(0, 14))
    result_axis.legend(frameon=False)
    style_axis(result_axis)
    save_figure(fig, output, "02_spatial_selection.png")

    fig, axes = plt.subplots(2, 1, figsize=(8.4, 5.4), sharex=True, sharey=True,
                             layout="constrained")
    shown = abs(time - ARRIVAL_S) <= 0.14
    for axis, (name, stacked) in zip(axes, stacks.items()):
        axis.plot(time[shown], clean[shown], color="#747d84", label="Clean reflection",
                  linewidth=1.2)
        axis.plot(time[shown], stacked[shown], color=COLORS[name], label=f"{name.capitalize()} stack",
                  alpha=0.88, linewidth=1.2)
        axis.set_ylabel("Amplitude")
        axis.legend(frameon=False, loc="upper right")
        style_axis(axis)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Same held-out gather, two selections of 16 traces (60 m model)")
    save_figure(fig, output, "03_heldout_waveforms.png")


def plot_prediction(summary, details, output):
    fig, (error_axis, comparison_axis) = plt.subplots(1, 2, figsize=(11.3, 4.6),
                                                      layout="constrained")
    for length, color in [(15, "#138175"), (60, "#326389")]:
        group = [row for row in summary if row["correlation_length_m"] == length]
        error_axis.plot(WINDOWS, [r["gap_mae_db"] for r in group], "o-", color=color,
                        label=f"{length} m correlation length")
    error_axis.set(xscale="log", xlabel="Training samples", ylabel="Gap prediction MAE (dB)",
                   title="Error predicting the benefit of spacing")
    error_axis.set_xticks(WINDOWS, labels=WINDOWS)
    error_axis.set_xticks([], minor=True)
    error_axis.legend(frameon=False)
    style_axis(error_axis)

    for window, color, alpha in [(min(WINDOWS), "#A74727", 0.23),
                                 (max(WINDOWS), "#326389", 0.56)]:
        values = [
            row for row in details if row["correlation_length_m"] == max(CORRELATION_LENGTHS_M)
            and row["training_samples"] == window and row["selection"] == "spaced"
        ]
        comparison_axis.scatter([r["measured_gain_db"] for r in values],
                                [r["predicted_gain_db"] for r in values],
                                s=14, alpha=alpha, color=color, label=f"{window} training samples")
    lo, hi = comparison_axis.get_ylim()
    comparison_axis.plot([lo, hi], [lo, hi], "--", color="#697680", linewidth=1,
                         label="Perfect prediction")
    comparison_axis.set(xlim=(lo, hi), ylim=(lo, hi), title="Spaced stack, 60 m correlation length",
                        xlabel="Measured held-out gain (dB)", ylabel="Predicted gain (dB)")
    comparison_axis.legend(frameon=False)
    style_axis(comparison_axis)
    save_figure(fig, output, "04_prediction_validation.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    output = parser.parse_args().output_dir
    output.mkdir(parents=True, exist_ok=True)

    time = np.arange(N_SAMPLES) * DT_S
    clean = ricker(time)
    baseline_seed, train_seed, test_seed = np.random.SeedSequence(SEED).spawn(3)
    baseline = run_baseline(np.random.default_rng(baseline_seed), clean)
    details, example = run_spatial(np.random.default_rng(train_seed),
                                    np.random.default_rng(test_seed), clean)
    summary = summarize(details)

    write_csv(output / "baseline_gain.csv", baseline)
    write_csv(output / "prediction_trials.csv", details)
    write_csv(output / "prediction_summary.csv", summary)
    plt.rcParams.update({"font.size": 10, "axes.titleweight": "bold",
                         "axes.titlesize": 12, "text.color": "#183140",
                         "axes.labelcolor": "#183140", "axes.edgecolor": "#8798a3"})
    plot_baseline(baseline, output)
    plot_spatial(summary, example, time, clean, output)
    plot_prediction(summary, details, output)

    for row in summary:
        print(f"L={row['correlation_length_m']:>2} m  M={row['training_samples']:>4}  "
              f"measured gap={row['measured_gap_db']:.2f} dB  "
              f"gap MAE={row['gap_mae_db']:.2f} dB  "
              f"rank agreement={row['rank_accuracy']:.1%}")
    print(f"Results: {output.resolve()}")


if __name__ == "__main__":
    main()
