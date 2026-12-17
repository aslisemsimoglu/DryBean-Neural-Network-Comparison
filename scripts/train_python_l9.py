import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import json
import time
import random
import hashlib
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    log_loss,
    classification_report,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "matlab_reference"
OUT = ROOT / "results" / "python_l9"
MODELS = ROOT / "models" / "python_l9"

SEED = 101
EPOCHS = 50
HIDDEN = 128

ARCHITECTURES = ["MLP", "RNN", "LSTM"]

DESIGN = [
    (0.0001, 32, 0.0001),
    (0.0001, 64, 0.0),
    (0.0001, 128, 0.001),
    (0.001, 32, 0.0),
    (0.001, 64, 0.001),
    (0.001, 128, 0.0001),
    (0.01, 32, 0.001),
    (0.01, 64, 0.0001),
    (0.01, 128, 0.0),
]

assert torch.cuda.is_available(), "CUDA required"

DEVICE = torch.device("cuda")

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True)

OUT.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

manifest = json.loads(
    (DATA / "manifest.json").read_text(encoding="utf-8")
)

for name, expected_hash in manifest["files"].items():
    actual_hash = hashlib.sha256(
        (DATA / name).read_bytes()
    ).hexdigest()

    assert actual_hash == expected_hash, name

CLASSES = manifest["classes"]
CLASS_MAP = {name: i for i, name in enumerate(CLASSES)}
LABELS = list(range(len(CLASSES)))

for a, b in itertools.combinations(range(3), 2):
    assert len({(row[a], row[b]) for row in DESIGN}) == 9


def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def load_partition(name):
    df = pd.read_csv(DATA / f"{name}.csv")

    x = df.drop(columns="Class").to_numpy(
        dtype=np.float32
    )

    y = df["Class"].map(CLASS_MAP).to_numpy(
        dtype=np.int64
    )

    assert x.shape == (
        manifest["partition_sizes"][name], 16
    )

    assert np.isfinite(x).all()
    assert set(y) == set(LABELS)

    return (
        torch.from_numpy(x).to(DEVICE),
        torch.from_numpy(y).to(DEVICE),
    )


X_TRAIN, Y_TRAIN = load_partition("train")
X_VAL, Y_VAL = load_partition("validation")
X_TEST, Y_TEST = load_partition("test")


class MLP(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 7),
        )

    def forward(self, x):
        return self.network(x)


class RecurrentClassifier(nn.Module):
    def __init__(self, architecture):
        super().__init__()

        recurrent = (
            nn.RNN if architecture == "RNN"
            else nn.LSTM
        )

        self.encoder = recurrent(
            input_size=1,
            hidden_size=HIDDEN,
            num_layers=1,
            batch_first=True,
        )

        self.output = nn.Linear(HIDDEN, 7)

    def forward(self, x):
        sequence = x.unsqueeze(-1)
        encoded, _ = self.encoder(sequence)

        return self.output(encoded[:, -1, :])


def create_model(architecture):
    if architecture == "MLP":
        model = MLP()
    else:
        model = RecurrentClassifier(architecture)

    for name, parameter in model.named_parameters():
        if "weight" in name:
            nn.init.xavier_uniform_(parameter)
        elif "bias" in name:
            nn.init.zeros_(parameter)

    return model.to(DEVICE)


def evaluate(model, x, y):
    model.eval()

    probabilities = []
    loss_sum = 0.0

    with torch.no_grad():
        for start in range(0, len(x), 512):
            xb = x[start:start + 512]
            yb = y[start:start + 512]

            logits = model(xb)

            loss_sum += nn.functional.cross_entropy(
                logits, yb, reduction="sum"
            ).item()

            probabilities.append(
                logits.softmax(dim=1).cpu().numpy()
            )

    p = np.concatenate(probabilities)
    true = y.cpu().numpy()
    pred = p.argmax(axis=1)

    assert np.isfinite(p).all()

    metrics = {
        "accuracy": float(accuracy_score(true, pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(true, pred)
        ),
        "macro_precision": float(
            precision_score(
                true, pred, labels=LABELS,
                average="macro", zero_division=0
            )
        ),
        "macro_recall": float(
            recall_score(
                true, pred, labels=LABELS,
                average="macro", zero_division=0
            )
        ),
        "macro_f1": float(
            f1_score(
                true, pred, labels=LABELS,
                average="macro", zero_division=0
            )
        ),
        "weighted_f1": float(
            f1_score(
                true, pred, labels=LABELS,
                average="weighted", zero_division=0
            )
        ),
        "cross_entropy": loss_sum / len(x),
        "roc_auc_ovr_macro": float(
            roc_auc_score(
                true, p, labels=LABELS,
                multi_class="ovr", average="macro"
            )
        ),
    }

    return metrics, true, pred, p


def save_json(path, data):
    temp = path.with_suffix(".tmp")

    temp.write_text(
        json.dumps(data, indent=2, allow_nan=False),
        encoding="utf-8"
    )

    temp.replace(path)


def summarize():
    rows = []

    for architecture in ARCHITECTURES:
        for number in range(1, 10):
            path = (
                OUT / f"{architecture}_{number:02d}"
                / "metrics.json"
            )

            if path.is_file():
                rows.append(json.loads(
                    path.read_text(encoding="utf-8")
                ))

    if rows:
        pd.DataFrame(rows).to_csv(
            OUT / "all_experiments.csv",
            index=False
        )

    return len(rows)


def train_experiment(architecture, number, lr, batch, l2):
    run_id = f"{architecture}_{number:02d}"

    folder = OUT / run_id
    folder.mkdir(parents=True, exist_ok=True)

    metrics_path = folder / "metrics.json"
    checkpoint = MODELS / f"{run_id}.pt"

    config = {
        "run_id": run_id,
        "architecture": architecture,
        "experiment": number,
        "learning_rate": lr,
        "batch_size": batch,
        "l2": l2,
        "seed": SEED,
        "epochs": EPOCHS,
        "hidden_size": HIDDEN if architecture != "MLP" else None,
        "data_manifest_sha256": hashlib.sha256(
            (DATA / "manifest.json").read_bytes()
        ).hexdigest(),
        "script_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
    }

    required = [
        folder / "history.csv",
        folder / "predictions.csv",
        folder / "confusion_matrix.csv",
        folder / "classification_report.csv",
        checkpoint,
    ]

    if metrics_path.is_file():
        existing = json.loads(
            metrics_path.read_text(encoding="utf-8")
        )

        assert all(
            existing[k] == v for k, v in config.items()
        ), f"Configuration mismatch: {run_id}"

        assert all(
            p.is_file() for p in required
        ), f"Incomplete experiment: {run_id}"

        print(f"SKIP {run_id}", flush=True)
        return

    seed_everything()
    model = create_model(architecture)

    weights = [
        p for name, p in model.named_parameters()
        if "weight" in name
    ]

    biases = [
        p for name, p in model.named_parameters()
        if "bias" in name
    ]

    optimizer = torch.optim.Adam(
        [
            {"params": weights, "weight_decay": l2},
            {"params": biases, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.999),
        eps=1e-8,
    )

    criterion = nn.CrossEntropyLoss()
    history = []

    best_loss = float("inf")
    best_state = None
    best_epoch = None

    generator = torch.Generator(device="cpu")
    generator.manual_seed(SEED)

    torch.cuda.synchronize()
    started = time.perf_counter()

    print(
        f"\nSTART {run_id} | lr={lr} "
        f"| batch={batch} | L2={l2}",
        flush=True
    )

    for epoch in range(1, EPOCHS + 1):
        model.train()

        order = torch.randperm(
            len(X_TRAIN), generator=generator
        ).to(DEVICE)

        running_loss = 0.0
        correct = 0

        for start in range(0, len(order), batch):
            idx = order[start:start + batch]

            xb = X_TRAIN[idx]
            yb = Y_TRAIN[idx]

            optimizer.zero_grad(set_to_none=True)

            logits = model(xb)
            loss = criterion(logits, yb)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss: {run_id}"
                )

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * len(idx)

            correct += (
                logits.argmax(dim=1) == yb
            ).sum().item()

        val, _, _, _ = evaluate(
            model, X_VAL, Y_VAL
        )

        history.append({
            "epoch": epoch,
            "train_loss": running_loss / len(X_TRAIN),
            "train_accuracy": correct / len(X_TRAIN),
            "validation_loss": val["cross_entropy"],
            "validation_accuracy": val["accuracy"],
            "validation_macro_f1": val["macro_f1"],
        })

        if val["cross_entropy"] < best_loss:
            best_loss = val["cross_entropy"]
            best_epoch = epoch

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"{run_id} epoch={epoch:02d}/{EPOCHS} "
                f"val_acc={val['accuracy']:.4f} "
                f"val_f1={val['macro_f1']:.4f}",
                flush=True
            )

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started

    assert best_state is not None

    model.load_state_dict(best_state)

    train, _, _, _ = evaluate(
        model, X_TRAIN, Y_TRAIN
    )

    val, _, _, _ = evaluate(
        model, X_VAL, Y_VAL
    )

    test, true, pred, probs = evaluate(
        model, X_TEST, Y_TEST
    )

    torch.save({
        "config": config,
        "state_dict": best_state,
        "classes": CLASSES,
        "best_epoch": best_epoch,
    }, checkpoint)

    pd.DataFrame(history).to_csv(
        folder / "history.csv", index=False
    )

    predictions = pd.DataFrame({
        "true": [CLASSES[i] for i in true],
        "predicted": [CLASSES[i] for i in pred],
    })

    for i, name in enumerate(CLASSES):
        predictions[f"prob_{name}"] = probs[:, i]

    predictions.to_csv(
        folder / "predictions.csv", index=False
    )

    cm = confusion_matrix(
        true, pred, labels=LABELS
    )

    assert cm.sum() == len(X_TEST)

    pd.DataFrame(
        cm, index=CLASSES, columns=CLASSES
    ).to_csv(folder / "confusion_matrix.csv")

    report = classification_report(
        true, pred,
        labels=LABELS,
        target_names=CLASSES,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).T.to_csv(
        folder / "classification_report.csv"
    )

    result = {
        **config,
        "best_epoch": best_epoch,
        "training_seconds": elapsed,
        "parameter_count": sum(
            p.numel() for p in model.parameters()
        ),
        "device": torch.cuda.get_device_name(0),
    }

    for name, values in [
        ("train", train),
        ("validation", val),
        ("test", test),
    ]:
        result.update({
            f"{name}_{key}": value
            for key, value in values.items()
        })

    save_json(metrics_path, result)

    completed = summarize()

    print(
        f"DONE {completed}/27 | {run_id} "
        f"| test_acc={test['accuracy']:.6f} "
        f"| test_f1={test['macro_f1']:.6f} "
        f"| seconds={elapsed:.2f}",
        flush=True
    )


def main():
    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("Train:", tuple(X_TRAIN.shape))
    print("Validation:", tuple(X_VAL.shape))
    print("Test:", tuple(X_TEST.shape))
    print("L9 DESIGN: PASS")

    for architecture in ARCHITECTURES:
        for number, (lr, batch, l2) in enumerate(
            DESIGN, start=1
        ):
            train_experiment(
                architecture, number, lr, batch, l2
            )

    assert summarize() == 27

    results = pd.read_csv(
        OUT / "all_experiments.csv"
    )

    assert len(results) == 27
    assert results["run_id"].nunique() == 27

    print("\n===== FINAL RESULTS =====")

    print(results[[
        "run_id",
        "learning_rate",
        "batch_size",
        "l2",
        "best_epoch",
        "validation_macro_f1",
        "test_accuracy",
        "test_macro_f1",
        "training_seconds",
    ]].to_string(index=False))

    print("\n===== ARCHITECTURE SUMMARY =====")

    print(results.groupby("architecture")[
        ["test_accuracy", "test_macro_f1"]
    ].agg(["mean", "std", "max"]))

    print("\nPYTHON_27_EXPERIMENTS_PASS")


if __name__ == "__main__":
    main()
