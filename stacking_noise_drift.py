"""Test transfer of stacking-gain predictions under spatial noise drift."""

import argparse
from pathlib import Path

import numpy as np

from stacking_experiment import (
    DT_S,
    N_SAMPLES,
    N_TRIALS,
    NOISE_SD,
    POSITIONS_M,
    SELECTIONS,
    measured_gain,
    predicted_gain,
    ricker,
    save_figure,
    style_axis,
    write_csv,
)
import matplotlib.pyplot as plt


SEED = 20261204
REFERENCE_LENGTH_M = 15
REFERENCE_SAMPLES = 1024
LOCAL_WINDOWS = (32, 256)
OUTER_SHARED_FRACTION = 0.70
SCENARIOS = {
    "matched": (15, 0.0),
    "long_range": (60, 0.0),
    "outer_coherent": (15, OUTER_SHARED_FRACTION),
}
SCENARIO_LABELS = ["Matched", "Longer range", "Outer coherence"]
METHOD_LABELS = {
    "frozen": "Reference (1024)",
    "local_32": "Target (32)",
    "local_256": "Target (256)",
}
METHOD_COLORS = {"frozen": "#A74727", "local_32": "#7D648F", "local_256": "#087D72"}

DISTANCES_M = abs(POSITIONS_M[:, None] - POSITIONS_M)
OUTER_PROFILE = np.clip((abs(POSITIONS_M - POSITIONS_M.mean()) - 80) / 50, 0, 1)


def noise_covariance(length_m, peak_shared_fraction):
    """Combine spatially correlated noise and a shared waveform at the outer traces."""
    loading = np.sqrt(peak_shared_fraction) * OUTER_PROFILE
    remaining = np.sqrt(1 - loading**2)
    background = np.exp(-DISTANCES_M / length_m) * np.outer(remaining, remaining)
    return NOISE_SD**2 * (background + np.outer(loading, loading))


def gains_from_covariance(covariance):
    return np.array([predicted_gain(covariance, indices) for indices in SELECTIONS.values()])


def estimate_gains(noise):
    return gains_from_covariance(np.cov(noise, rowvar=True))


def run_trials(clean):
    streams = np.random.SeedSequence(SEED).spawn(1 + 2 * len(SCENARIOS))
    reference_rng = np.random.default_rng(streams[0])
    reference_factor = np.linalg.cholesky(noise_covariance(REFERENCE_LENGTH_M, 0))
    reference_predictions = [
        estimate_gains(reference_factor @ reference_rng.standard_normal(
            (len(POSITIONS_M), REFERENCE_SAMPLES)))
        for _ in range(N_TRIALS)
    ]
    rows = []
    for index, (scenario, (length, fraction)) in enumerate(SCENARIOS.items()):
        calibration_rng = np.random.default_rng(streams[1 + 2 * index])
        heldout_rng = np.random.default_rng(streams[2 + 2 * index])
        covariance = noise_covariance(length, fraction)
        factor = np.linalg.cholesky(covariance)
        theoretical = gains_from_covariance(covariance)
        for trial, reference in enumerate(reference_predictions, start=1):
            calibration = factor @ calibration_rng.standard_normal(
                (len(POSITIONS_M), max(LOCAL_WINDOWS)))
            heldout_noise = factor @ heldout_rng.standard_normal((len(POSITIONS_M), N_SAMPLES))
            heldout_gather = heldout_noise + clean
            measured = np.array([
                measured_gain(heldout_noise[ix], heldout_gather[ix].mean(axis=0), clean)
                for ix in SELECTIONS.values()
            ])
            measured_gap = measured[1] - measured[0]
            estimates = {"frozen": reference}
            estimates.update({
                f"local_{window}": estimate_gains(calibration[:, :window])
                for window in LOCAL_WINDOWS
            })
            for method, predicted in estimates.items():
                predicted_gap = predicted[1] - predicted[0]
                chosen = int(predicted_gap > 0)
                rows.append({
                    "scenario": scenario,
                    "trial": trial,
                    "method": method,
                    "adjacent_theory_db": theoretical[0],
                    "spaced_theory_db": theoretical[1],
                    "adjacent_predicted_db": predicted[0],
                    "spaced_predicted_db": predicted[1],
                    "adjacent_measured_db": measured[0],
                    "spaced_measured_db": measured[1],
                    "predicted_gap_db": predicted_gap,
                    "measured_gap_db": measured_gap,
                    "rank_correct": int(chosen == int(measured_gap > 0)),
                    "selection_loss_db": measured.max() - measured[chosen],
                })
    return rows


def summarize(rows):
    results = []
    for scenario in SCENARIOS:
        for method in METHOD_LABELS:
            group = [r for r in rows if r["scenario"] == scenario and r["method"] == method]
            adjacent_errors = [r["adjacent_predicted_db"] - r["adjacent_measured_db"] for r in group]
            spaced_errors = [r["spaced_predicted_db"] - r["spaced_measured_db"] for r in group]
            gap_errors = [r["predicted_gap_db"] - r["measured_gap_db"] for r in group]
            results.append({
                "scenario": scenario,
                "method": method,
                "trial_count": len(group),
                "adjacent_bias_db": np.mean(adjacent_errors),
                "spaced_bias_db": np.mean(spaced_errors),
                "mean_gain_mae_db": np.mean(np.abs(adjacent_errors + spaced_errors)),
                "predicted_gap_db": np.mean([r["predicted_gap_db"] for r in group]),
                "measured_gap_db": np.mean([r["measured_gap_db"] for r in group]),
                "gap_mae_db": np.mean(np.abs(gap_errors)),
                "rank_accuracy": np.mean([r["rank_correct"] for r in group]),
                "mean_selection_loss_db": np.mean([r["selection_loss_db"] for r in group]),
            })
    return results


def run_coherence_sweep():
    rows = []
    for fraction in np.linspace(0, 0.85, 171):
        adjacent, spaced = gains_from_covariance(noise_covariance(REFERENCE_LENGTH_M, fraction))
        rows.append({"peak_shared_fraction": fraction, "adjacent_theory_db": adjacent,
                     "spaced_theory_db": spaced, "theory_gap_db": spaced - adjacent})
    return rows


def crossover_fraction(sweep):
    for a, b in zip(sweep, sweep[1:]):
        if a["theory_gap_db"] > 0 >= b["theory_gap_db"]:
            delta = a["theory_gap_db"] / (a["theory_gap_db"] - b["theory_gap_db"])
            return a["peak_shared_fraction"] + delta * (
                b["peak_shared_fraction"] - a["peak_shared_fraction"])
    raise ValueError("Sweep does not span a ranking reversal")


def plot_drift(summary, output):
    frozen = [r for r in summary if r["method"] == "frozen"]
    x = np.arange(len(SCENARIO_LABELS))
    fig, (bias, gap) = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained")
    for axis, comparisons in [
        (bias, [("adjacent_bias_db", "Adjacent", "#326389"),
                ("spaced_bias_db", "Spaced", "#A74727")]),
        (gap, [("predicted_gap_db", "Frozen prediction", "#D77C4A"),
               ("measured_gap_db", "Independent validation", "#087D72")]),
    ]:
        for offset, (key, label, color) in zip((-0.18, 0.18), comparisons):
            bars = axis.bar(x + offset, [r[key] for r in frozen], width=0.33,
                            label=label, color=color)
            axis.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
        axis.set_xticks(x, labels=SCENARIO_LABELS)
        axis.axhline(0, color="#748691", linewidth=0.85)
        axis.legend(frameon=False, loc="upper left")
        style_axis(axis)
    bias.set(title="Drift can bias individual gain predictions",
             ylabel="Mean predicted minus measured gain (dB)", ylim=(-0.8, 6.9))
    gap.set(title="Outer coherence reverses the better selection",
            ylabel="Spaced minus adjacent gain (dB)", ylim=(-2.65, 5.4))
    save_figure(fig, output, "01_drift_and_predictions.png")


def plot_recalibration(summary, output):
    x = np.arange(len(SCENARIO_LABELS))
    fig, (gap, rank) = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained")
    for offset, method in zip((-0.24, 0.0, 0.24), METHOD_LABELS):
        group = [r for r in summary if r["method"] == method]
        options = dict(width=0.22, label=METHOD_LABELS[method], color=METHOD_COLORS[method])
        bars = gap.bar(x + offset, [r["gap_mae_db"] for r in group], **options)
        gap.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
        bars = rank.bar(x + offset, [100 * r["rank_accuracy"] for r in group], **options)
        labels = [f"{value:.1f}".rstrip("0").rstrip(".") + "%"
                  for value in (100 * r["rank_accuracy"] for r in group)]
        rank.bar_label(bars, labels=labels, padding=3, fontsize=8)
    for axis in (gap, rank):
        axis.set_xticks(x, labels=SCENARIO_LABELS)
        style_axis(axis)
    gap.set(title="Predicting how much better a selection is", ylabel="Gain difference MAE (dB)",
            ylim=(0, 6.8))
    gap.legend(frameon=False, title="Calibration window (samples)")
    rank.set(title="Identifying the better selection", ylabel="Rank agreement (%)", ylim=(0, 112))
    save_figure(fig, output, "02_local_recalibration.png")


def plot_crossover(sweep, crossing, summary, output):
    fig, axis = plt.subplots(figsize=(8.4, 4.7), layout="constrained")
    x = 100 * np.array([r["peak_shared_fraction"] for r in sweep])
    y = np.array([r["theory_gap_db"] for r in sweep])
    axis.plot(x, y, color="#326389", linewidth=2, label="Theoretical gain difference")
    axis.fill_between(x, 0, y, where=y >= 0, color="#087D72", alpha=0.13, interpolate=True)
    axis.fill_between(x, 0, y, where=y <= 0, color="#A74727", alpha=0.15, interpolate=True)
    axis.axhline(0, color="#677883", linewidth=0.85)
    axis.axvline(100 * crossing, color="#677883", linewidth=1, linestyle="--")
    axis.annotate(f"Equal gains at about {crossing:.1%}", (100 * crossing, 0),
                  xytext=(8, 22), textcoords="offset points", fontsize=10)
    observed = [r for r in summary if r["scenario"] == "outer_coherent" and r["method"] == "frozen"][0]
    axis.scatter(100 * OUTER_SHARED_FRACTION, observed["measured_gap_db"], marker="D", s=40,
                 facecolor="white", edgecolor="#A74727", zorder=3, label="Independent simulation")
    axis.set(title="Concentrated shared noise can reverse the selection advantage",
             xlabel="Shared fraction of noise power on the outermost traces (%)",
             ylabel="Spaced minus adjacent gain (dB)", xlim=(0, 85), ylim=(-2.8, 4.3))
    axis.text(2, 3.63, "Spaced selection favored", color="#087D72", fontsize=10)
    axis.text(2, -2.38, "Adjacent selection favored", color="#A74727", fontsize=10)
    axis.legend(frameon=False, loc="upper right")
    style_axis(axis)
    save_figure(fig, output, "03_coherence_crossover.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_output = Path(__file__).resolve().parent / "results" / "noise_drift"
    parser.add_argument("--output-dir", type=Path, default=default_output)
    output = parser.parse_args().output_dir
    output.mkdir(parents=True, exist_ok=True)

    rows = run_trials(ricker(np.arange(N_SAMPLES) * DT_S))
    summary = summarize(rows)
    sweep = run_coherence_sweep()
    crossing = crossover_fraction(sweep)
    write_csv(output / "drift_trials.csv", rows)
    write_csv(output / "drift_summary.csv", summary)
    write_csv(output / "coherence_sweep.csv", sweep)
    plt.rcParams.update({"font.size": 10, "axes.titleweight": "bold", "axes.titlesize": 12,
                         "text.color": "#183140", "axes.labelcolor": "#183140",
                         "axes.edgecolor": "#8798a3"})
    plot_drift(summary, output)
    plot_recalibration(summary, output)
    plot_crossover(sweep, crossing, summary, output)

    for r in summary:
        print(f"{r['scenario']:<15} {r['method']:<9} signed gap {r['predicted_gap_db']:+.2f}"
              f" / {r['measured_gap_db']:+.2f} dB | gap MAE {r['gap_mae_db']:.2f} dB"
              f" | rank {r['rank_accuracy']:.1%} | loss {r['mean_selection_loss_db']:.2f} dB")
    print(f"Crossover in the specified outer-noise model: {crossing:.2%}")
    print(f"Results: {output.resolve()}")


if __name__ == "__main__":
    main()
