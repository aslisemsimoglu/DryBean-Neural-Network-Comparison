from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "python_l9"
FIGURES = ROOT / "figures" / "python_l9"
DATA = ROOT / "data" / "matlab_reference"

FIGURES.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RESULTS / "all_experiments.csv")
matlab = pd.read_csv(DATA / "matlab_results.csv")
matlab = matlab[matlab["Oran"].astype(str) == "60_40"]

architectures = ["MLP", "RNN", "LSTM"]
colors = ["#315C89", "#287D78", "#B77932"]

manifest = json.loads(
    (DATA / "manifest.json").read_text()
)
classes = manifest["classes"]

assert len(df) == 27
assert df["run_id"].nunique() == 27
assert df.groupby("architecture").size().eq(9).all()

reference = pd.read_csv(DATA / "test.csv")

for row in df.itertuples():
    folder = RESULTS / row.run_id

    pred = pd.read_csv(folder / "predictions.csv")
    hist = pd.read_csv(folder / "history.csv")
    cm = pd.read_csv(
        folder / "confusion_matrix.csv", index_col=0
    )

    assert len(pred) == 5444
    assert len(hist) == 50
    assert hist["epoch"].tolist() == list(range(1, 51))
    assert pred["true"].equals(reference["Class"])

    probs = pred[
        [f"prob_{c}" for c in classes]
    ].to_numpy()

    assert np.isfinite(probs).all()
    assert (probs >= 0).all()
    assert np.allclose(probs.sum(axis=1), 1, atol=1e-5)

    expected_pred = np.array(classes)[probs.argmax(axis=1)]
    assert np.array_equal(expected_pred, pred["predicted"])

    acc = accuracy_score(pred["true"], pred["predicted"])
    f1 = f1_score(
        pred["true"], pred["predicted"],
        labels=classes, average="macro"
    )

    assert np.isclose(acc, row.test_accuracy)
    assert np.isclose(f1, row.test_macro_f1)

    expected_cm = confusion_matrix(
        pred["true"], pred["predicted"], labels=classes
    )

    assert np.array_equal(cm.to_numpy(), expected_cm)

    checkpoint = ROOT / "models" / "python_l9" / f"{row.run_id}.pt"
    assert checkpoint.is_file()

    print("AUDIT PASS:", row.run_id)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

def save(fig, name):
    fig.tight_layout()
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(
            FIGURES / f"{name}.{ext}",
            dpi=600,
            bbox_inches="tight",
            facecolor="white"
        )
    plt.close(fig)

# 1-2: Accuracy and macro F1 across all 27 experiments.

for metric, label, multiplier in [
    ("test_accuracy", "Test accuracy (%)", 100),
    ("test_macro_f1", "Test macro F1", 1),
]:
    fig, ax = plt.subplots(figsize=(10, 5))

    for arch, color in zip(architectures, colors):
        part = df[df.architecture == arch].sort_values("experiment")
        ax.plot(
            part.experiment,
            part[metric] * multiplier,
            marker="o", linewidth=1.8,
            color=color, label=arch
        )

    ax.set_xlabel("L9 experiment")
    ax.set_ylabel(label)
    ax.set_xticks(range(1, 10))
    ax.grid(alpha=0.2)
    ax.legend()

    save(fig, metric + "_comparison")

# 3-4: Architecture distributions.

for metric, label, multiplier in [
    ("test_accuracy", "Test accuracy (%)", 100),
    ("test_macro_f1", "Test macro F1", 1),
]:
    fig, ax = plt.subplots(figsize=(7, 5))

    values = [
        df.loc[df.architecture == a, metric] * multiplier
        for a in architectures
    ]

    bp = ax.boxplot(
        values, tick_labels=architectures,
        patch_artist=True, showmeans=True
    )

    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)

    ax.set_ylabel(label)
    ax.grid(axis="y", alpha=0.2)

    save(fig, metric + "_distribution")

# 5-10: Hyperparameter main effects.

for metric, label, multiplier in [
    ("test_accuracy", "Mean test accuracy (%)", 100),
    ("test_macro_f1", "Mean test macro F1", 1),
]:
    for factor in ["learning_rate", "batch_size", "l2"]:
        fig, ax = plt.subplots(figsize=(7, 5))

        for arch, color in zip(architectures, colors):
            part = df[df.architecture == arch]
            grouped = part.groupby(factor)[metric].mean()

            ax.plot(
                range(len(grouped)),
                grouped.values * multiplier,
                marker="o", color=color,
                label=arch, linewidth=1.8
            )

        ax.set_xticks(
            range(len(grouped)),
            [f"{v:g}" for v in grouped.index]
        )
        ax.set_xlabel(factor.replace("_", " ").title())
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
        ax.legend()

        save(fig, f"effect_{factor}_{metric}")

# Select each architecture using validation macro F1.

selected = (
    df.sort_values(
        ["validation_macro_f1", "run_id"],
        ascending=[False, True]
    )
    .groupby("architecture", sort=False)
    .head(1)
)

selected.to_csv(
    RESULTS / "validation_selected_models.csv",
    index=False
)

# Training curves and confusion matrices.

for row in selected.itertuples():
    folder = RESULTS / row.run_id
    hist = pd.read_csv(folder / "history.csv")

    for kind in ["loss", "accuracy"]:
        fig, ax = plt.subplots(figsize=(8, 5))

        ax.plot(
            hist.epoch, hist[f"train_{kind}"],
            label="Training", color="#315C89"
        )

        ax.plot(
            hist.epoch, hist[f"validation_{kind}"],
            label="Validation", color="#B77932"
        )

        ax.axvline(
            row.best_epoch,
            linestyle="--", color="gray",
            label="Selected checkpoint"
        )

        ax.set_xlabel("Epoch")
        ax.set_ylabel(kind.title())
        ax.set_title(row.run_id)
        ax.legend()
        ax.grid(alpha=0.2)

        save(fig, f"{row.run_id}_{kind}")

    cm = pd.read_csv(
        folder / "confusion_matrix.csv",
        index_col=0
    ).to_numpy()

    normalized = cm / cm.sum(axis=1, keepdims=True)

    for matrix, suffix, fmt in [
        (cm, "counts", "d"),
        (normalized, "normalized", ".2f")
    ]:
        fig, ax = plt.subplots(figsize=(8, 7))

        image = ax.imshow(matrix, cmap="Blues")
        fig.colorbar(image, ax=ax, fraction=0.046)

        ax.set_xticks(
            range(7), classes, rotation=45, ha="right"
        )
        ax.set_yticks(range(7), classes)

        for i in range(7):
            for j in range(7):
                ax.text(
                    j, i, format(matrix[i, j], fmt),
                    ha="center", va="center",
                    color=(
                        "white" if matrix[i, j] > matrix.max()/2
                        else "black"
                    )
                )

        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_title(row.run_id)

        save(fig, f"{row.run_id}_confusion_{suffix}")

# MATLAB comparison.

comparison = []

for arch in [1, 2, 3]:
    part = matlab[matlab.Mimari == arch]

    comparison.append({
        "model": f"MATLAB YSA-{arch}",
        "mean_accuracy": part.TestAccuracy.mean(),
        "max_accuracy": part.TestAccuracy.max(),
        "mean_macro_f1": part.TestMacroF1.mean(),
        "max_macro_f1": part.TestMacroF1.max(),
    })

for arch in architectures:
    part = df[df.architecture == arch]

    comparison.append({
        "model": f"Python {arch}",
        "mean_accuracy": part.test_accuracy.mean() * 100,
        "max_accuracy": part.test_accuracy.max() * 100,
        "mean_macro_f1": part.test_macro_f1.mean(),
        "max_macro_f1": part.test_macro_f1.max(),
    })

comparison = pd.DataFrame(comparison)

comparison.to_csv(
    RESULTS / "matlab_python_comparison.csv",
    index=False
)

fig, ax = plt.subplots(figsize=(10, 5))

x = np.arange(len(comparison))

ax.bar(
    x - 0.18, comparison.mean_accuracy,
    width=0.36, label="Mean", color="#315C89"
)

ax.bar(
    x + 0.18, comparison.max_accuracy,
    width=0.36, label="Maximum", color="#287D78"
)

ax.set_xticks(
    x, comparison.model, rotation=20, ha="right"
)

ax.set_ylabel("Test accuracy (%)")
ax.set_ylim(0, 100)
ax.legend()
ax.grid(axis="y", alpha=0.2)

save(fig, "matlab_python_comparison")

# Computational efficiency.

for metric, label in [
    ("training_seconds", "Mean training time (s)"),
    ("parameter_count", "Trainable parameters"),
]:
    fig, ax = plt.subplots(figsize=(7, 5))

    grouped = df.groupby("architecture")[metric].mean()
    grouped = grouped.reindex(architectures)

    bars = ax.bar(
        grouped.index, grouped.values, color=colors
    )

    ax.bar_label(bars, fmt="%.2f" if metric == "training_seconds" else "%.0f")
    ax.set_ylabel(label)
    ax.grid(axis="y", alpha=0.2)

    save(fig, metric)

# Duplicate overlap audit.

partitions = {
    name: pd.read_csv(DATA / f"{name}.csv")
    for name in ["train", "validation", "test"]
}

row_sets = {
    name: set(map(tuple, table.to_numpy()))
    for name, table in partitions.items()
}

overlap = {}

for a, b in [
    ("train", "validation"),
    ("train", "test"),
    ("validation", "test"),
]:
    overlap[f"{a}_{b}"] = len(row_sets[a] & row_sets[b])

(RESULTS / "duplicate_overlap_audit.json").write_text(
    json.dumps(overlap, indent=2)
)

print("\n===== DUPLICATE OVERLAP =====")
print(overlap)

print("\n===== VALIDATION-SELECTED MODELS =====")
print(selected[[
    "run_id", "best_epoch", "validation_macro_f1",
    "test_accuracy", "test_macro_f1", "parameter_count"
]].to_string(index=False))

print("\n===== MATLAB COMPARISON =====")
print(comparison.to_string(index=False))

print("\nTotal training seconds:", df.training_seconds.sum())
print("PNG figures:", len(list(FIGURES.glob("*.png"))))
print("PDF figures:", len(list(FIGURES.glob("*.pdf"))))
print("SVG figures:", len(list(FIGURES.glob("*.svg"))))

print("\nRESULTS_AND_FIGURES_PASS")
