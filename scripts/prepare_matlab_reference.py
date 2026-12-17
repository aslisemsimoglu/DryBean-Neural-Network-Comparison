import os
import json
import shutil
import hashlib
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MATLAB = Path(os.environ["MATLAB_PROJECT_ROOT"])
OUT = ROOT / "data" / "matlab_reference"

MAT = MATLAB / "01_Veri" / "DryBean_VeriBolmeleri.mat"
XLSX = MATLAB / "01_Veri" / "Dry_Bean_Dataset.xlsx"
RESULTS = MATLAB / "06_Sonuc_Tablolari" / "Tum_Deney_Sonuclari.csv"

for path in (MAT, XLSX, RESULTS):
    assert path.is_file(), path

df = pd.read_excel(XLSX)
assert df.shape == (13611, 17)
assert df["Class"].nunique() == 7

raw = df.drop(columns="Class").to_numpy(dtype=np.float64)
labels = df["Class"].astype(str).to_numpy()

expected = {
    "train": 7351,
    "validation": 816,
    "test": 5444,
}

fields = {
    "train": ("XTrain", "idxTrain"),
    "validation": ("XVal", "idxVal"),
    "test": ("XTest", "idxTest"),
}

partitions = {}
indices = {}

with h5py.File(MAT, "r") as f:
    g = f["veriBolmeleri"]

    def read_field(name):
        ref = g[name][0, 0]
        return np.asarray(f[ref])

    mu = read_field("mu").reshape(-1)
    sigma = read_field("sigma").reshape(-1)

    assert mu.shape == sigma.shape == (16,)
    assert np.isfinite(mu).all()
    assert np.isfinite(sigma).all()
    assert (sigma > 0).all()

    for name, (x_field, idx_field) in fields.items():
        X = read_field(x_field).T.astype(np.float32)

        original_idx = read_field(idx_field).reshape(-1)
        assert np.equal(original_idx, np.floor(original_idx)).all()

        idx = original_idx.astype(np.int64) - 1

        assert X.shape == (expected[name], 16)
        assert len(idx) == len(X)
        assert len(np.unique(idx)) == len(idx)
        assert idx.min() >= 0 and idx.max() < len(df)
        assert np.isfinite(X).all()

        reconstructed = (raw[idx] - mu) / sigma

        np.testing.assert_allclose(
            X, reconstructed,
            rtol=1e-4, atol=1e-4
        )

        y = labels[idx]
        assert len(np.unique(y)) == 7

        table = pd.DataFrame(
            X, columns=df.columns[:-1]
        )
        table["Class"] = y

        partitions[name] = table
        indices[name] = idx

        print(f"{name}: {X.shape} | alignment PASS")

all_idx = np.concatenate(list(indices.values()))

assert len(all_idx) == 13611
assert np.array_equal(
    np.sort(all_idx), np.arange(13611)
)

reference = pd.read_csv(RESULTS)

assert len(reference) == 27

matched = reference[
    reference["Oran"].astype(str).eq("60_40")
]

assert len(matched) == 9

for col, count in [
    ("TrainN", 7351),
    ("ValN", 816),
    ("TestN", 5444),
]:
    assert matched[col].eq(count).all(), col

OUT.mkdir(parents=True, exist_ok=True)

for name, table in partitions.items():
    table.to_csv(
        OUT / f"{name}.csv", index=False
    )

np.savez_compressed(
    OUT / "split_indices.npz", **indices
)

shutil.copy2(RESULTS, OUT / "matlab_results.csv")

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

manifest = {
    "dataset": "UCI Dry Bean",
    "total_samples": 13611,
    "features": 16,
    "classes": sorted(set(labels)),
    "split": "60_40",
    "partition_sizes": expected,
    "source_mat_sha256": sha256(MAT),
    "source_xlsx_sha256": sha256(XLSX),
    "source_results_sha256": sha256(RESULTS),
    "preprocessing": "Original MATLAB standardized features",
    "duplicate_rows": int(df.duplicated().sum()),
    "partition_overlap": 0,
    "index_alignment_verified": True,
    "files": {
        p.name: sha256(p)
        for p in sorted(OUT.iterdir())
        if p.is_file() and p.name != "manifest.json"
    },
}

(OUT / "manifest.json").write_text(
    json.dumps(manifest, indent=2),
    encoding="utf-8"
)

print("\n===== MATLAB BASELINE =====")
print(matched.to_string(index=False))

print("\n===== DATA MANIFEST =====")
print(json.dumps(manifest, indent=2))

print("\nMATLAB_REFERENCE_EXPORT_PASS")
