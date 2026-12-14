"""Deterministic Stage 3 configuration selection & learning-curve subsets (5,000 configs)."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from rf_trap_forward.inverse_training import load_inverse_dataset, split_inverse_dataset  # noqa: E402
from stage3_common import (  # noqa: E402
    DATA_CSV,
    F_TARGET_COLS,
    REPO_ROOT,
    STAGE3_DIR,
    W_TARGET_COLS,
    json_out,
    sha256_file,
    w_to_f,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Select and freeze 4,000 train + 1,000 test Stage 3 configs.")
    parser.add_argument("--n-train", type=int, default=4000)
    parser.add_argument("--n-test", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260301)
    args = parser.parse_args(argv)

    df = pd.read_csv(DATA_CSV)
    ds = load_inverse_dataset(DATA_CSV)
    split = split_inverse_dataset(ds, test_size=0.2, random_state=42)

    if len(df) != 51974 or split.train_indices.size != 41579 or split.test_indices.size != 10395:
        raise RuntimeError(
            f"Unexpected dataset split sizes: total={len(df)}, train={split.train_indices.size}, test={split.test_indices.size}"
        )

    rng = np.random.default_rng(args.seed)
    tr_pick = np.sort(rng.choice(split.train_indices, size=args.n_train, replace=False))
    te_pick = np.sort(rng.choice(split.test_indices, size=args.n_test, replace=False))

    overlap = set(tr_pick.tolist()) & set(te_pick.tolist())
    if overlap:
        raise RuntimeError(f"Train/test index overlap detected: {len(overlap)}")

    rows = []
    for split_name, idx_arr in (("train", tr_pick), ("test", te_pick)):
        sub = df.iloc[idx_arr].copy()
        for row_idx, r in zip(idx_arr, sub.to_dict(orient="records"), strict=True):
            # Verify F-order matches W-order transform
            w_vec = np.asarray([float(r[c]) for c in W_TARGET_COLS], dtype=float)
            f_vec = np.asarray([float(r[c]) for c in F_TARGET_COLS], dtype=float)
            if not np.allclose(w_to_f(w_vec), f_vec, rtol=0.0, atol=1.0e-15):
                raise RuntimeError(f"W-to-F transform mismatch on sample_id={r['sample_id']}")

            item = {
                "sample_id": int(r["sample_id"]),
                "original_row_index": int(row_idx),
                "source_seed": int(r["seed"]),
                "split": split_name,
            }
            for c in W_TARGET_COLS:
                item[c] = float(r[c])
            for c in F_TARGET_COLS:
                item[c] = float(r[c])
            for k in range(1, 4):
                item[f"hist_min{k}_x_m"] = float(r[f"min{k}_x_m"])
                item[f"hist_min{k}_y_m"] = float(r[f"min{k}_y_m"])
            item["hist_min_pairwise_distance_m"] = float(r["min_pairwise_distance_m"])
            rows.append(item)

    out_df = pd.DataFrame(rows)
    if not out_df["sample_id"].is_unique:
        raise RuntimeError("Duplicate sample_id in selected_5000")

    cfg_dir = STAGE3_DIR / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    selected_csv = cfg_dir / "selected_5000.csv"
    out_df.to_csv(selected_csv, index=False)

    # Pre-generate nested learning-curve index sets (relative to selected train rows: sample_ids)
    lc_sizes = [250, 500, 1000, 2000, 4000]
    lc_seeds = [159180, 159181, 159182]
    train_sids = out_df.loc[out_df["split"] == "train", "sample_id"].to_numpy(dtype=np.int64)
    lc_subsets: dict[str, dict[str, list[int]]] = {}
    for s in lc_seeds:
        lc_rng = np.random.default_rng(s)
        perm = train_sids[lc_rng.permutation(len(train_sids))]
        lc_subsets[str(s)] = {str(n): np.sort(perm[:n]).tolist() for n in lc_sizes}
    json_out(
        cfg_dir / "learning_curve_subsets.json",
        {
            "sizes": lc_sizes,
            "seeds": lc_seeds,
            "subsets_by_seed_sample_ids": lc_subsets,
        },
    )

    try:
        head_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        head_sha = "unknown"

    meta = {
        "source_csv": str(DATA_CSV.relative_to(REPO_ROOT).as_posix()),
        "source_csv_sha256": sha256_file(DATA_CSV),
        "selected_csv": str(selected_csv.relative_to(REPO_ROOT).as_posix()),
        "selected_csv_sha256": sha256_file(selected_csv),
        "git_head_sha": head_sha,
        "split_protocol": {"test_size": 0.2, "random_state": 42},
        "selection_seed": int(args.seed),
        "n_train": int((out_df["split"] == "train").sum()),
        "n_test": int((out_df["split"] == "test").sum()),
        "n_total": int(len(out_df)),
        "source_seed_counts_train": {
            str(k): int(v)
            for k, v in out_df.loc[out_df["split"] == "train", "source_seed"].value_counts().sort_index().items()
        },
        "source_seed_counts_test": {
            str(k): int(v)
            for k, v in out_df.loc[out_df["split"] == "test", "source_seed"].value_counts().sort_index().items()
        },
        "train_test_overlap_count": 0,
    }
    json_out(cfg_dir / "selection_meta.json", meta)
    print(f"Froze selected_5000.csv ({len(out_df)} rows: {meta['n_train']} train, {meta['n_test']} test)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
