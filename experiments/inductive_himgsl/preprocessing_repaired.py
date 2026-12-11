"""
Train-only float64 descriptor preprocessing for Phase 4A (BBBP Fusion Repair).

Fixes the float32 variance overflow on RDKit `Ipc` (column 42) and extreme
outlier spikes (20-40 sigma) while preserving all 299 columns and strictly
isolating Validation and Test molecules from all fitted statistics.
"""

import json
import os
import numpy as np
import torch


def load_raw_descriptors_float64(desc_file_path: str) -> np.ndarray:
    """Load descriptor rows from TSV file directly into float64."""
    rows = []
    with open(desc_file_path, "r", encoding="utf-8") as f:
        f.readline()  # Header: mol_id \t feats_csv
        for line in f:
            line = line.rstrip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) >= 2:
                rows.append([float(x) for x in parts[1].split(",") if x])
    return np.array(rows, dtype=np.float64)


def fit_repaired_train_only_preprocessing(
    desc_raw_f64: np.ndarray,
    train_idx: list[int],
    val_idx: list[int],
    test_idx: list[int],
    descriptor_names: list[str] | None = None,
    skew_threshold: float = 3.0,
    min_unique_continuous: int = 20,
    clip_limit: float = 5.0,
    eps_const: float = 1e-12,
) -> tuple[torch.Tensor, dict]:
    """
    Fit and apply leak-free float64 descriptor preprocessing using Train only.

    Steps:
      1. Work in float64 from raw values.
      2. Compute per-column medians on finite Train values; impute non-finite entries.
      3. Detect raw constant Train columns (std < eps_const).
      4. On Train only, detect extremely skewed continuous features
         (unique > min_unique_continuous and (|skew| > skew_threshold or |max| > 1e6) or col==42),
         and apply signed log1p: sign(x) * log1p(|x|).
      5. Compute post-transform Train mean and std in float64.
      6. Zero out post-transform constant Train columns explicitly across all splits;
         standardize non-constant columns via (x - train_mean) / train_std.
      7. Clip standardized values symmetrically to [-clip_limit, clip_limit].
      8. Verify strict finiteness of stats and outputs, then cast to float32.
    """
    raw = np.asarray(desc_raw_f64, dtype=np.float64)
    if raw.dtype != np.float64:
        raise TypeError(f"Expected float64 raw array, got {raw.dtype}")

    n_total, n_feat = raw.shape
    if descriptor_names is None:
        descriptor_names = [f"col_{c}" for c in range(n_feat)]

    # Verify disjoint indices (leakage guard)
    tr_set, va_set, te_set = set(train_idx), set(val_idx), set(test_idx)
    assert tr_set.isdisjoint(va_set) and tr_set.isdisjoint(te_set) and va_set.isdisjoint(te_set)

    train_raw = raw[train_idx]
    nonfinite_raw_total = int(np.sum(~np.isfinite(raw)))
    nonfinite_raw_train = int(np.sum(~np.isfinite(train_raw)))

    # Step 2: Median imputation fit strictly on finite Train entries
    train_medians = np.zeros(n_feat, dtype=np.float64)
    for c in range(n_feat):
        col_tr = train_raw[:, c]
        fin = col_tr[np.isfinite(col_tr)]
        train_medians[c] = float(np.median(fin)) if len(fin) > 0 else 0.0

    imputed = raw.copy()
    imputed_counts = {"train": 0, "val": 0, "test": 0}
    for split_name, idx in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        imputed_counts[split_name] = int(np.sum(~np.isfinite(imputed[idx])))
    for c in range(n_feat):
        mask = ~np.isfinite(imputed[:, c])
        if np.any(mask):
            imputed[mask, c] = train_medians[c]

    # Step 3: Raw float64 Train statistics & constant check
    train_imp = imputed[train_idx]
    raw_train_mean = np.mean(train_imp, axis=0, dtype=np.float64)
    raw_train_std = np.std(train_imp, axis=0, dtype=np.float64)
    const_raw_mask = raw_train_std < eps_const

    # Also record float32 std overflow check for audit comparison
    with np.errstate(over="ignore", invalid="ignore"):
        f32_std = np.std(train_imp.astype(np.float32), axis=0)
    f32_overflow_cols = [
        {"col": int(c), "name": descriptor_names[c], "f64_std": float(raw_train_std[c])}
        for c in np.where(~np.isfinite(f32_std))[0]
    ]

    # Step 4: Predefined Train-only rule for extremely skewed continuous features
    skew_transform_mask = np.zeros(n_feat, dtype=bool)
    raw_train_skew = np.zeros(n_feat, dtype=np.float64)
    skewed_cols_detail = []
    for c in range(n_feat):
        if const_raw_mask[c]:
            continue
        v = train_imp[:, c]
        sk = float(np.mean(((v - raw_train_mean[c]) / raw_train_std[c]) ** 3))
        raw_train_skew[c] = sk
        n_uniq = int(np.unique(v).size)
        abs_max = float(np.max(np.abs(v)))
        if n_uniq > min_unique_continuous and (abs(sk) > skew_threshold or abs_max > 1e6):
            skew_transform_mask[c] = True
            skewed_cols_detail.append({
                "col": int(c),
                "name": descriptor_names[c],
                "train_unique": n_uniq,
                "raw_train_skew": sk,
                "raw_train_min": float(np.min(v)),
                "raw_train_max": float(np.max(v)),
                "raw_train_std_f64": float(raw_train_std[c]),
            })

    transformed = imputed.copy()
    if np.any(skew_transform_mask):
        sub = transformed[:, skew_transform_mask]
        transformed[:, skew_transform_mask] = np.sign(sub) * np.log1p(np.abs(sub))

    # Step 5: Post-transform Train mean & std in float64
    train_trans = transformed[train_idx]
    trans_train_mean = np.mean(train_trans, axis=0, dtype=np.float64)
    trans_train_std = np.std(train_trans, axis=0, dtype=np.float64)

    # Step 6: Explicit constant-column handling (set constant columns identically to 0.0)
    const_final_mask = const_raw_mask | (trans_train_std < eps_const)
    const_cols_detail = [
        {"col": int(c), "name": descriptor_names[c], "train_value": float(trans_train_mean[c])}
        for c in np.where(const_final_mask)[0]
    ]

    scale = np.where(const_final_mask, 1.0, trans_train_std)
    standardized = (transformed - trans_train_mean) / scale
    standardized[:, const_final_mask] = 0.0

    # Record pre-clip tail statistics
    preclip_stats = {}
    for split_name, idx in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        arr = standardized[idx]
        preclip_stats[split_name] = {
            "max_abs": float(np.max(np.abs(arr))),
            "entries_gt_clip": int(np.sum(np.abs(arr) > clip_limit)),
            "entries_gt_10": int(np.sum(np.abs(arr) > 10.0)),
            "mean_l2": float(np.mean(np.linalg.norm(arr, axis=1))),
        }

    # Step 7: Symmetrical fixed standardization clipping
    clipped = np.clip(standardized, -clip_limit, clip_limit)

    # Record post-clip tail statistics & Ipc audit
    postclip_stats = {}
    for split_name, idx in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        arr = clipped[idx]
        postclip_stats[split_name] = {
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "max_abs": float(np.max(np.abs(arr))),
            "mean_l2": float(np.mean(np.linalg.norm(arr, axis=1))),
        }

    ipc_col = 42
    ipc_train_post = clipped[train_idx, ipc_col]
    ipc_val_post = clipped[val_idx, ipc_col]

    # Step 8: Convert to float32 only after stable float64 preprocessing and clipping
    final_f32 = clipped.astype(np.float32)

    all_stats_finite = bool(
        np.all(np.isfinite(train_medians))
        and np.all(np.isfinite(raw_train_mean))
        and np.all(np.isfinite(raw_train_std))
        and np.all(np.isfinite(trans_train_mean))
        and np.all(np.isfinite(trans_train_std))
    )
    all_values_finite = bool(np.all(np.isfinite(final_f32)))
    if not (all_stats_finite and all_values_finite):
        raise FloatingPointError("Non-finite values detected in repaired descriptor preprocessing.")

    stats = {
        "pipeline_version": "phase4a_float64_signed_log1p_clip5",
        "num_molecules_total": int(n_total),
        "descriptor_dim": int(n_feat),
        "train_molecules_fit_count": int(len(train_idx)),
        "val_molecules_count": int(len(val_idx)),
        "test_molecules_count": int(len(test_idx)),
        "raw_nonfinite_total": nonfinite_raw_total,
        "raw_nonfinite_train": nonfinite_raw_train,
        "imputed_counts_by_split": imputed_counts,
        "float32_std_overflow_cols_detected": f32_overflow_cols,
        "skew_rule": {
            "transform": "sign(x) * log1p(|x|)",
            "fit_on": "train_only",
            "min_unique_continuous": int(min_unique_continuous),
            "abs_skew_gt": float(skew_threshold),
            "abs_max_gt": 1e6,
            "num_transformed_columns": int(np.sum(skew_transform_mask)),
            "transformed_col_indices": [int(c) for c in np.where(skew_transform_mask)[0]],
            "transformed_columns_detail": skewed_cols_detail,
        },
        "constant_columns": {
            "handling_rule": "explicitly zeroed across train/val/test if train_std < 1e-12",
            "count": int(np.sum(const_final_mask)),
            "col_indices": [int(c) for c in np.where(const_final_mask)[0]],
            "detail": const_cols_detail,
        },
        "clipping_rule": {
            "lower": float(-clip_limit),
            "upper": float(clip_limit),
            "preclip_by_split": preclip_stats,
            "postclip_by_split": postclip_stats,
        },
        "ipc_col42_audit": {
            "raw_train_min": float(np.min(train_imp[:, ipc_col])),
            "raw_train_max": float(np.max(train_imp[:, ipc_col])),
            "raw_train_std_f64": float(raw_train_std[ipc_col]),
            "log1p_train_mean_f64": float(trans_train_mean[ipc_col]),
            "log1p_train_std_f64": float(trans_train_std[ipc_col]),
            "post_train_min": float(np.min(ipc_train_post)),
            "post_train_max": float(np.max(ipc_train_post)),
            "post_train_std": float(np.std(ipc_train_post)),
            "post_val_min": float(np.min(ipc_val_post)),
            "post_val_max": float(np.max(ipc_val_post)),
        },
        "post_transform_mean_summary_f64": {
            "min": float(np.min(trans_train_mean)),
            "max": float(np.max(trans_train_mean)),
            "mean": float(np.mean(trans_train_mean)),
        },
        "post_transform_std_summary_f64": {
            "min": float(np.min(trans_train_std)),
            "max": float(np.max(trans_train_std)),
            "mean": float(np.mean(trans_train_std)),
        },
        "finite_check_all_statistics": all_stats_finite,
        "finite_check_all_splits_float32": all_values_finite,
    }

    return torch.tensor(final_f32, dtype=torch.float32), stats


def load_descriptor_names(schema_path: str) -> list[str]:
    with open(schema_path, "r", encoding="utf-8") as f:
        schema = json.load(f)
    return list(schema["all_feature_names"])
