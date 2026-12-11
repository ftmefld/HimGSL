#!/usr/bin/env python3
"""
verify_graph_isolation.py
=========================
Standalone graph isolation verification script for Inductive HimGSL V2.
Addresses Reviewer R3-9 concerns about train/validation/test graph isolation.

This script imports the actual production implementation from:
  experiments/inductive_himgsl_v2/models_fusion_v2.py
  experiments/inductive_himgsl_v2/models_repair.py
  experiments/inductive_himgsl_v2/data_prep.py
  experiments/inductive_himgsl_v2/preprocessing_repaired.py
  experiments/inductive_himgsl_v2/train_fusion_v2.py

It does NOT retrain any models. It operates on existing checkpoints only.

Usage
-----
Smoke test (BACE, split_seed=42, train_seed=42):
    python verify_graph_isolation.py --mode smoke --dataset bace --split_seed 42

Full audit on split_seed=42 across all 8 datasets:
    python verify_graph_isolation.py --mode full --split_seed 42 --train_seed 42

Full audit (all datasets, all seeds):
    python verify_graph_isolation.py --mode full

With explicit checkpoint:
    python verify_graph_isolation.py --mode full --dataset bace --split_seed 42 \
        --checkpoint experiments/inductive_himgsl_v2/bace_split42_512/final_best_checkpoint.pth
"""

import os
import sys
import json
import csv
import copy
import time
import hashlib
import argparse
import traceback
import warnings
import numpy as np
import torch
import torch.nn as nn

warnings.filterwarnings("ignore", category=UserWarning)
try:
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
except Exception:
    pass

# ---------------------------------------------------------------------------
# Path Setup — resolve production module locations
# ---------------------------------------------------------------------------
SCRIPT_DIR   = os.path.abspath(os.path.dirname(__file__))
HIMGSL_V2    = os.path.join(SCRIPT_DIR, "experiments", "inductive_himgsl_v2")
GCNSA_V2     = os.path.join(SCRIPT_DIR, "experiments", "inductive_gcnsa_v2")
HGNN_DIR     = os.path.join(SCRIPT_DIR, "git-hgnn")
BBBP_REV_DIR = os.path.join(SCRIPT_DIR, "experiments", "himgsl_bbbp_3seed_revision")

for p in [HIMGSL_V2, GCNSA_V2, HGNN_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

# Production imports
try:
    import data_prep as dp
    import models_fusion_v2 as M
    import models_repair as MR
    import preprocessing_repaired as PR
    from train_fusion_v2 import MaskedSmoothL1Loss
    from loader import MoleculeDataset
    from torch_geometric.loader import DataLoader
    PROD_IMPORT_OK = True
    PROD_IMPORT_ERROR = None
except Exception as exc:
    PROD_IMPORT_OK = False
    PROD_IMPORT_ERROR = str(exc)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
FLOAT_TOL_STRICT  = 0.0          # exact equality (index membership, topology)
FLOAT_TOL_FP32    = 1e-5         # single-precision noise floor
FLOAT_TOL_BATCH   = 1e-4         # batching / ordering tolerance (documented)
FLOAT_TOL_EMBED   = 1e-5         # embedding comparison

DATASETS = ["bace", "bbbp", "clintox", "sider", "tox21", "freesolv", "esol", "lipophilicity"]
SPLIT_SEEDS = [0, 42, 88, 100, 123]
TRAIN_SEED  = 42

DATASET_TASK_TYPE = {
    "bace": "classification", "bbbp": "classification",
    "clintox": "classification", "sider": "classification",
    "tox21": "classification",
    "freesolv": "regression", "esol": "regression", "lipophilicity": "regression"
}

DATASET_NUM_TASKS = {
    "bace": 1, "bbbp": 1, "clintox": 2, "sider": 27,
    "tox21": 12, "freesolv": 1, "esol": 1, "lipophilicity": 1
}

DATASET_HGNN_DEPTH = {
    "sider": 7, "clintox": 5, "esol": 5, "freesolv": 5,
    "lipophilicity": 5, "bace": 5, "tox21": 5, "bbbp": 3
}

DATASET_HGNN_HIDDEN = {
    "freesolv": 256,
    "bace": 512, "bbbp": 512, "clintox": 512, "sider": 512,
    "tox21": 512, "esol": 512, "lipophilicity": 512
}

# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def set_deterministic_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sha256_file(path):
    """SHA-256 of a file on disk."""
    if not path or not os.path.exists(path):
        return "FILE_NOT_FOUND"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def git_commit_hash(directory=SCRIPT_DIR):
    """Best-effort git commit hash of the working directory."""
    import subprocess
    try:
        result = subprocess.run(
            ["git", "-C", directory, "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return "NO_GIT_REPO"


GIT_HASH = git_commit_hash()


def ensure_hgnn_relative_dataset_cwd():
    """
    BatchMolGraph in git-hgnn/featurization.py opens relative path:
      './/dataset//{data_name}//raw//process_all.pkl'
    Verify it exists from current working directory (or raise clear guidance).
    """
    return os.path.exists(os.path.join(os.getcwd(), "dataset"))


def checkpoint_path_for(dataset, split_seed):
    """Return best checkpoint path for a given dataset + split_seed, or None."""
    candidate_dirs = []
    if split_seed == 88:
        candidate_dirs.append(os.path.join(HIMGSL_V2, dataset))
    else:
        candidate_dirs.append(os.path.join(HIMGSL_V2, f"{dataset}_split{split_seed}_512"))
        candidate_dirs.append(os.path.join(HIMGSL_V2, f"{dataset}_split{split_seed}"))

    if dataset == "bbbp":
        candidate_dirs.append(os.path.join(BBBP_REV_DIR, "himgsl", f"seed_{split_seed}"))

    ckpt_names = [
        "final_best_checkpoint.pth",
        "best_inductive_himgsl_v2_model.pth",
        "stage2_best_checkpoint.pth",
        "stage1_best_checkpoint.pth",
    ]
    for d in candidate_dirs:
        for name in ckpt_names:
            p = os.path.join(d, name)
            if os.path.exists(p):
                return p
    return None


def inspect_run_spec(dataset, ckpt_path):
    """
    Inspect config.json, metrics.json, preprocessing_stats.json, and checkpoint
    state_dict tensors so the exact production model and preprocessing mode are used.
    """
    spec = {
        "fusion_mode": "stabilized",
        "prep_mode": "repaired",
        "fusion_type": "original",
        "fusion_param_matched": False,
        "gcnsa_hd": 512,
        "hgnn_hidden": DATASET_HGNN_HIDDEN.get(dataset, 512),
        "hgnn_depth": DATASET_HGNN_DEPTH.get(dataset, 3),
        "K": 2,
        "inter_gsl_propagation_depth": None,
        "desc_dim": 299,
        "loss_fn": "default",
        "config_path": None,
        "state_dict": None,
    }

    if ckpt_path and os.path.exists(ckpt_path):
        ckpt_dir = os.path.dirname(ckpt_path)
        cfg_path = os.path.join(ckpt_dir, "config.json")
        met_path = os.path.join(ckpt_dir, "metrics.json")
        prep_path = os.path.join(ckpt_dir, "preprocessing_stats.json")

        if os.path.exists(cfg_path):
            spec["config_path"] = cfg_path
            try:
                with open(cfg_path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                spec["fusion_mode"] = cfg.get("fusion_mode") or "legacy"
                spec["prep_mode"] = cfg.get("prep_mode") or "legacy"
                spec["fusion_type"] = cfg.get("fusion_type") or "original"
                spec["fusion_param_matched"] = bool(cfg.get("fusion_param_matched", False))
                spec["gcnsa_hd"] = int(cfg.get("gcnsa_hd") or spec["gcnsa_hd"])
                spec["hgnn_hidden"] = int(cfg.get("hgnn_hidden") or spec["hgnn_hidden"])
                if cfg.get("hgnn_depth") is not None:
                    spec["hgnn_depth"] = int(cfg["hgnn_depth"])
                elif dataset == "bace":
                    spec["hgnn_depth"] = 3
                spec["K"] = int(cfg.get("K") or 2)
                spec["inter_gsl_propagation_depth"] = cfg.get("inter_gsl_propagation_depth")
                spec["desc_dim"] = int(cfg.get("descriptor_dimension") or spec["desc_dim"])
                spec["loss_fn"] = cfg.get("loss_fn") or "default"
            except Exception:
                pass
        else:
            # e.g., himgsl_bbbp_3seed_revision (legacy fusion & legacy prep unless stats say otherwise)
            spec["fusion_mode"] = "legacy"
            spec["prep_mode"] = "legacy"
            if os.path.exists(prep_path):
                try:
                    with open(prep_path, "r", encoding="utf-8") as f:
                        ps = json.load(f)
                    if "pipeline_version" in ps:
                        spec["prep_mode"] = "repaired"
                except Exception:
                    pass
            if os.path.exists(met_path):
                try:
                    with open(met_path, "r", encoding="utf-8") as f:
                        met = json.load(f)
                    if met.get("hgnn_depth") is not None:
                        spec["hgnn_depth"] = int(met["hgnn_depth"])
                    if met.get("hgnn_hidden") is not None:
                        spec["hgnn_hidden"] = int(met["hgnn_hidden"])
                    if met.get("fusion_mode") is not None:
                        spec["fusion_mode"] = met["fusion_mode"]
                    if met.get("prep_mode") is not None:
                        spec["prep_mode"] = met["prep_mode"]
                except Exception:
                    pass

        try:
            raw_ckpt = torch.load(ckpt_path, map_location="cpu")
            if isinstance(raw_ckpt, dict) and "model_state_dict" in raw_ckpt:
                st = raw_ckpt["model_state_dict"]
            elif isinstance(raw_ckpt, dict) and "state_dict" in raw_ckpt:
                st = raw_ckpt["state_dict"]
            else:
                st = raw_ckpt
            spec["state_dict"] = st
            if isinstance(st, dict):
                if "ln_g.weight" in st:
                    spec["fusion_mode"] = "stabilized"
                elif "bn_g.weight" in st:
                    spec["fusion_mode"] = "legacy"
                if "hgnn.encoder.W_h.weight" in st:
                    spec["hgnn_hidden"] = int(st["hgnn.encoder.W_h.weight"].shape[0])
                if "gcnsa.structurel.weight3" in st:
                    spec["gcnsa_hd"] = int(st["gcnsa.structurel.weight3"].shape[1])
                if "fpn.net.0.weight" in st:
                    spec["desc_dim"] = int(st["fpn.net.0.weight"].shape[1])
        except Exception:
            pass

    return spec


def run_preprocessing_pipeline(desc_raw_np, train_idx, val_idx, test_idx, prep_mode):
    """
    Run the exact production preprocessing pipeline and also return the
    training-fitted vectors (medians, mean, std) for strict T3/T6 comparison.
    """
    if prep_mode == "repaired":
        raw_f64 = np.asarray(desc_raw_np, dtype=np.float64)
        desc_norm_t, stats = PR.fit_repaired_train_only_preprocessing(
            raw_f64, train_idx, val_idx, test_idx
        )
        # Recompute exact training arrays via same logic for elementwise audit
        n_feat = raw_f64.shape[1]
        train_raw = raw_f64[train_idx]
        medians = np.zeros(n_feat, dtype=np.float64)
        for c in range(n_feat):
            fin = train_raw[:, c][np.isfinite(train_raw[:, c])]
            medians[c] = float(np.median(fin)) if len(fin) > 0 else 0.0
        imputed = raw_f64.copy()
        for c in range(n_feat):
            mask = ~np.isfinite(imputed[:, c])
            if np.any(mask):
                imputed[mask, c] = medians[c]
        train_imp = imputed[train_idx]
        raw_mean = np.mean(train_imp, axis=0, dtype=np.float64)
        raw_std = np.std(train_imp, axis=0, dtype=np.float64)
        const_raw = raw_std < 1e-12
        skew_mask = np.zeros(n_feat, dtype=bool)
        for c in range(n_feat):
            if const_raw[c]:
                continue
            v = train_imp[:, c]
            sk = float(np.mean(((v - raw_mean[c]) / raw_std[c]) ** 3))
            if np.unique(v).size > 20 and (abs(sk) > 3.0 or float(np.max(np.abs(v))) > 1e6):
                skew_mask[c] = True
        trans = imputed.copy()
        if np.any(skew_mask):
            sub = trans[:, skew_mask]
            trans[:, skew_mask] = np.sign(sub) * np.log1p(np.abs(sub))
        t_mean = np.mean(trans[train_idx], axis=0, dtype=np.float64)
        t_std = np.std(trans[train_idx], axis=0, dtype=np.float64)
        return desc_norm_t, stats, {"medians": medians, "mean": t_mean, "std": t_std}
    else:
        raw_f32 = np.asarray(desc_raw_np, dtype=np.float32)
        desc_norm_t, stats = dp.fit_train_only_preprocessing(
            raw_f32, train_idx, val_idx, test_idx
        )
        n_feat = raw_f32.shape[1]
        train_desc = raw_f32[train_idx].copy()
        medians = np.zeros(n_feat, dtype=np.float32)
        for col in range(n_feat):
            vals = train_desc[:, col]
            fin = vals[np.isfinite(vals)]
            medians[col] = np.median(fin) if len(fin) > 0 else 0.0
        imputed = raw_f32.copy()
        for col in range(n_feat):
            mask = ~np.isfinite(imputed[:, col])
            imputed[mask, col] = medians[col]
        train_imp = imputed[train_idx]
        t_mean = np.mean(train_imp, axis=0)
        t_std = np.std(train_imp, axis=0)
        return desc_norm_t, stats, {"medians": medians, "mean": t_mean, "std": t_std}


def safe_array_max_abs_diff(a: np.ndarray, b: np.ndarray) -> tuple[float, int]:
    """
    Compute max |a - b| cleanly when legacy float32 std overflows identically to +inf
    (e.g., RDKit Ipc column 42). Any mismatched inf/nan returns inf.
    Returns (max_finite_diff, matched_inf_count).
    """
    a_inf = np.isinf(a)
    b_inf = np.isinf(b)
    if not np.array_equal(a_inf, b_inf):
        return float("inf"), 0
    if np.any(a_inf):
        if not np.array_equal(np.sign(a[a_inf]), np.sign(b[b_inf])):
            return float("inf"), 0
    a_nan = np.isnan(a)
    b_nan = np.isnan(b)
    if not np.array_equal(a_nan, b_nan):
        return float("nan"), 0
    fin = np.isfinite(a) & np.isfinite(b)
    if not np.any(fin):
        return 0.0, int(np.sum(a_inf))
    return float(np.max(np.abs(a[fin] - b[fin]))), int(np.sum(a_inf))


def load_raw_descriptors_tsv(desc_file_path: str) -> np.ndarray:
    desc_rows = []
    with open(desc_file_path, "r", encoding="utf-8") as f:
        f.readline()
        for line in f:
            parts = line.rstrip().split("\t")
            if len(parts) >= 2:
                desc_rows.append([float(x) for x in parts[1].split(",") if x])
    return np.array(desc_rows, dtype=np.float64)


def load_dataset_artifacts(dataset, split_seed, prep_mode="repaired", train_seed=TRAIN_SEED, device="cpu"):
    """Load all production artifacts needed for isolation tests."""
    import pandas as pd
    hgnn_data_path = os.path.join(HGNN_DIR, "dataset", dataset)
    smiles_path = os.path.join(hgnn_data_path, "processed", "smiles.csv")
    if not os.path.exists(smiles_path):
        raise FileNotFoundError(f"SMILES file not found: {smiles_path}")
    smiles_list = pd.read_csv(smiles_path, header=None)[0].tolist()

    train_idx, val_idx, test_idx = dp.get_scaffold_split_indices(
        smiles_list, split_seed=split_seed
    )

    all_ecfp4 = dp.generate_ecfp4_fingerprints(smiles_list, n_bits=1024, radius=2)
    train_ecfp4 = all_ecfp4[train_idx]

    adj_norm, adj_bool, graph_stats = dp.build_jaccard_train_graph(train_ecfp4, threshold=0.3)
    adj_norm    = adj_norm.to(device)
    adj_bool_t  = adj_bool.to(device)
    deg_fixed   = (adj_bool + torch.eye(len(train_idx))).sum(dim=1).to(device)
    all_ecfp4_t = torch.tensor(all_ecfp4, dtype=torch.float32, device=device)

    desc_corr = os.path.join(HGNN_DIR, "dataset", f"{dataset}_3d_rdkit_features_corrected.txt")
    desc_std  = os.path.join(HGNN_DIR, "dataset", f"{dataset}_3d_rdkit_features.txt")
    if os.path.exists(desc_corr):
        desc_file_path = desc_corr
    elif os.path.exists(desc_std):
        desc_file_path = desc_std
    else:
        desc_file_path = None

    desc_exists = desc_file_path is not None and os.path.exists(desc_file_path)
    desc_aligned = False
    desc_align_msg = "No descriptor file"
    all_desc_norm = None
    prep_stats = None
    prep_arrays = None
    desc_raw_np = None

    if desc_exists:
        desc_aligned, _, desc_align_msg = dp.verify_descriptor_alignment(dataset, smiles_list, desc_file_path)
        if desc_aligned:
            desc_raw_np = load_raw_descriptors_tsv(desc_file_path)
            if desc_raw_np.shape[0] == len(smiles_list):
                all_desc_norm, prep_stats, prep_arrays = run_preprocessing_pipeline(
                    desc_raw_np, train_idx, val_idx, test_idx, prep_mode
                )
                all_desc_norm = all_desc_norm.to(device)

    return dict(
        smiles_list=smiles_list,
        all_ecfp4=all_ecfp4,
        all_ecfp4_t=all_ecfp4_t,
        train_adj_norm=adj_norm,
        train_adj_bool=adj_bool_t,
        graph_stats=graph_stats,
        deg_fixed_train=deg_fixed,
        all_desc_norm=all_desc_norm,
        prep_stats=prep_stats,
        prep_arrays=prep_arrays,
        desc_raw_np=desc_raw_np,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        desc_file_path=desc_file_path,
        desc_exists=desc_exists,
        desc_aligned=desc_aligned,
        desc_align_msg=desc_align_msg,
        hgnn_data_path=hgnn_data_path,
        prep_mode=prep_mode,
    )


def make_model(dataset, device, spec):
    """Instantiate exact production fusion architecture matching checkpoint spec."""
    num_tasks = DATASET_NUM_TASKS.get(dataset, 1)
    atom_fdim = 89
    bond_fdim = 98
    gcnsa_hd = spec["gcnsa_hd"]
    hgnn_hidden = spec["hgnn_hidden"]
    hgnn_depth = spec["hgnn_depth"]
    desc_dim = spec["desc_dim"]
    K = spec["K"]
    prop_depth = spec["inter_gsl_propagation_depth"]

    gcnsa = M.InductiveGCNSAV2Encoder(
        nfeat=1024, nhid=gcnsa_hd, dropout1=0.3,
        epsilon=0.9, r=3, K=K,
        inter_gsl_propagation_depth=prop_depth
    )
    hgnn = M.FHGNN(
        data_name=dataset, atom_fdim=atom_fdim, bond_fdim=bond_fdim,
        hidden_size=hgnn_hidden, depth=hgnn_depth, device=device, out_dim=num_tasks
    )

    if spec["fusion_mode"] == "stabilized":
        fpn = MR.FPNLayerNorm(fp_dim=desc_dim, hidden_dim_fpn=64, dropout_fpn=0.5)
        ft = spec.get("fusion_type", "original")
        pm = spec.get("fusion_param_matched", False)
        if ft == "bilinear_no_gate":
            model = MR.StabilizedBilinearNoGateFusionV2(
                gcnsa, hgnn, fpn, gcnsa_dim=gcnsa_hd * 2, hgnn_dim=hgnn_hidden,
                fpn_dim=64, out_dim=num_tasks, hidden_dim=64, dropout_rate=0.5, param_matched=pm
            )
        elif ft == "gate_no_bilinear":
            model = MR.StabilizedGateNoBilinearFusionV2(
                gcnsa, hgnn, fpn, gcnsa_dim=gcnsa_hd * 2, hgnn_dim=hgnn_hidden,
                fpn_dim=64, out_dim=num_tasks, hidden_dim=64, dropout_rate=0.5, param_matched=pm
            )
        elif ft == "concatenation":
            model = MR.StabilizedConcatenationFusionV2(
                gcnsa, hgnn, fpn, gcnsa_dim=gcnsa_hd * 2, hgnn_dim=hgnn_hidden,
                fpn_dim=64, out_dim=num_tasks, hidden_dim=64, dropout_rate=0.5, param_matched=pm
            )
        elif ft == "weighted_sum":
            model = MR.StabilizedWeightedSumFusionV2(
                gcnsa, hgnn, fpn, gcnsa_dim=gcnsa_hd * 2, hgnn_dim=hgnn_hidden,
                fpn_dim=64, out_dim=num_tasks, hidden_dim=64, dropout_rate=0.5, param_matched=pm
            )
        elif ft in ("single_head_attention", "attention"):
            model = MR.StabilizedAttentionFusionV2(
                gcnsa, hgnn, fpn, gcnsa_dim=gcnsa_hd * 2, hgnn_dim=hgnn_hidden,
                fpn_dim=64, out_dim=num_tasks, hidden_dim=64, dropout_rate=0.5, param_matched=pm
            )
        else:
            model = MR.StabilizedGatedBilinearFusionV2(
                gcnsa, hgnn, fpn, gcnsa_dim=gcnsa_hd * 2, hgnn_dim=hgnn_hidden,
                fpn_dim=64, out_dim=num_tasks, hidden_dim=64, dropout_rate=0.5
            )
    else:
        fpn = M.FPN(fp_dim=desc_dim, hidden_dim_fpn=64, dropout_fpn=0.5)
        ft = spec.get("fusion_type", "original")
        pm = spec.get("fusion_param_matched", False)
        if ft == "bilinear_no_gate":
            model = M.BilinearNoGateFusionV2(
                gcnsa, hgnn, fpn, gcnsa_dim=gcnsa_hd * 2, hgnn_dim=hgnn_hidden,
                fpn_dim=64, out_dim=num_tasks, hidden_dim=64, dropout_rate=0.5, param_matched=pm
            )
        elif ft == "gate_no_bilinear":
            model = M.GateNoBilinearFusionV2(
                gcnsa, hgnn, fpn, gcnsa_dim=gcnsa_hd * 2, hgnn_dim=hgnn_hidden,
                fpn_dim=64, out_dim=num_tasks, hidden_dim=64, dropout_rate=0.5, param_matched=pm
            )
        elif ft == "concatenation":
            model = M.ConcatenationFusionV2(
                gcnsa, hgnn, fpn, gcnsa_dim=gcnsa_hd * 2, hgnn_dim=hgnn_hidden,
                fpn_dim=64, out_dim=num_tasks, hidden_dim=64, dropout_rate=0.5, param_matched=pm
            )
        elif ft == "weighted_sum":
            model = M.WeightedSumFusionV2(
                gcnsa, hgnn, fpn, gcnsa_dim=gcnsa_hd * 2, hgnn_dim=hgnn_hidden,
                fpn_dim=64, out_dim=num_tasks, hidden_dim=64, dropout_rate=0.5, param_matched=pm
            )
        elif ft in ("single_head_attention", "attention"):
            model = M.AttentionFusionV2(
                gcnsa, hgnn, fpn, gcnsa_dim=gcnsa_hd * 2, hgnn_dim=hgnn_hidden,
                fpn_dim=64, out_dim=num_tasks, hidden_dim=64, dropout_rate=0.5, param_matched=pm
            )
        else:
            model = M.GatedBilinearTransformerFusionV2(
                gcnsa, hgnn, fpn, gcnsa_dim=gcnsa_hd * 2, hgnn_dim=hgnn_hidden,
                fpn_dim=64, out_dim=num_tasks
            )

    return model.to(device)


def try_load_checkpoint(model, ckpt_path, spec, device):
    """Load checkpoint strictly into model. Returns (loaded_ok, strict_ok, msg)."""
    if not ckpt_path or not os.path.exists(ckpt_path):
        return False, False, "No checkpoint path"
    try:
        state = spec.get("state_dict")
        if state is None:
            raw = torch.load(ckpt_path, map_location=device)
            if isinstance(raw, dict) and "model_state_dict" in raw:
                state = raw["model_state_dict"]
            elif isinstance(raw, dict) and "state_dict" in raw:
                state = raw["state_dict"]
            else:
                state = raw
        model.load_state_dict(state, strict=True)
        model.to(device)
        return True, True, "strict=True OK"
    except Exception as exc:
        try:
            model.load_state_dict(state, strict=False)
            model.to(device)
            return True, False, f"strict=False fallback: {exc}"
        except Exception as exc2:
            return False, False, f"Load failed: {exc2}"


def mutate_pyg_inmemory_y(mol_dataset, indices, task_type):
    """
    Mutate PyG InMemoryDataset underlying storage (_data.y) at given graph indices
    while preserving missing-label masks (0 for classification, NaN for regression).
    """
    y_store = mol_dataset._data.y
    y_slices = mol_dataset.slices["y"]
    modified_count = 0
    for idx in indices:
        s = int(y_slices[idx].item())
        e = int(y_slices[idx + 1].item())
        if task_type == "classification":
            # Only flip observed (+1 / -1); keep missing (0) unchanged
            obs = y_store[s:e] != 0
            if torch.any(obs):
                y_store[s:e] = torch.where(obs, -y_store[s:e], y_store[s:e])
                modified_count += 1
        else:
            # Regression: shift observed finite labels; keep NaN unchanged
            obs = torch.isfinite(y_store[s:e].to(torch.float32))
            if torch.any(obs):
                y_store[s:e] = torch.where(obs, -y_store[s:e] + 10.0, y_store[s:e])
                modified_count += 1
    return modified_count


def mutate_mol_graphs_dict(mol_graphs_orig, heldout_smiles):
    """
    Create a shallow-copied mol_graphs dict where held-out HiMolGraph objects have
    their atom and bond features (f_atoms, f_bonds) perturbed in memory.
    Returns (mol_graphs_pert, modified_count).
    """
    mol_graphs_pert = dict(mol_graphs_orig)
    modified = 0
    for smi in heldout_smiles:
        if smi in mol_graphs_pert:
            mg = copy.deepcopy(mol_graphs_pert[smi])
            if hasattr(mg, "f_atoms") and mg.f_atoms:
                mg.f_atoms = [[float(v) + 5.0 for v in row] for row in mg.f_atoms]
            if hasattr(mg, "f_bonds") and mg.f_bonds:
                mg.f_bonds = [[float(v) + 3.0 for v in row] for row in mg.f_bonds]
            mol_graphs_pert[smi] = mg
            modified += 1
    return mol_graphs_pert, modified


def compute_loss_and_mask(logits, batch, criterion, task_type, y_mean=None, y_std=None):
    actual_bs = logits.shape[0]
    num_tasks = logits.shape[1]
    y = batch.y.view(actual_bs, num_tasks).to(torch.float32)
    if task_type == "classification":
        is_valid = (y ** 2 > 0)
        target = (y + 1) / 2
    else:
        is_valid = ~torch.isnan(y)
        if y_mean is not None and y_std is not None:
            target = (y - y_mean) / (y_std + 1e-8)
        else:
            target = y
    loss = criterion(logits, target, is_valid)
    return loss, is_valid


def get_regression_stats(mol_dataset, train_idx, device):
    train_subset = mol_dataset[torch.tensor(train_idx)]
    train_targets = torch.cat([b.y.view(-1) for b in train_subset], dim=0).to(torch.float32)
    valid = ~torch.isnan(train_targets)
    return train_targets[valid].mean().to(device), train_targets[valid].std().to(device)


# ---------------------------------------------------------------------------
# Result Record
# ---------------------------------------------------------------------------

class AuditRecord:
    def __init__(self):
        self.rows = []

    def add(self, *, dataset, split_seed, train_seed, test_id, impl,
            condition, observed, tolerance, status, source_file, function, note=""):
        self.rows.append({
            "dataset":          dataset,
            "split_seed":       split_seed,
            "model_seed":       train_seed,
            "test_id":          test_id,
            "audited_impl":     impl,
            "expected_cond":    condition,
            "observed_value":   str(observed),
            "numerical_tol":    str(tolerance),
            "status":           status,
            "source_file":      source_file,
            "function":         function,
            "git_commit":       GIT_HASH,
            "note":             note,
        })

    def to_csv(self, path):
        fieldnames = [
            "dataset", "split_seed", "model_seed", "test_id", "audited_impl",
            "expected_cond", "observed_value", "numerical_tol", "status",
            "source_file", "function", "git_commit", "note"
        ]
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(self.rows)

    def to_json(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.rows, f, indent=2)

    def summary(self):
        total   = len(self.rows)
        passed  = sum(1 for r in self.rows if r["status"] == "PASS")
        failed  = sum(1 for r in self.rows if r["status"] == "FAIL")
        not_run = sum(1 for r in self.rows if r["status"] == "NOT_RUN")
        return {"total": total, "passed": passed, "failed": failed, "not_run": not_run}


# ---------------------------------------------------------------------------
# T1 — Training Graph Membership
# ---------------------------------------------------------------------------

def run_T1(arts, dataset, split_seed, train_seed, records, device, model=None, K=2, prop_depth=None):
    """T1: Verify index disjointness and that initial & learned training graphs contain only training molecules."""
    impl = "data_prep.get_scaffold_split_indices + data_prep.build_jaccard_train_graph"
    src  = "experiments/inductive_himgsl_v2/data_prep.py"
    fn   = "get_scaffold_split_indices / build_jaccard_train_graph"

    train_idx = arts["train_idx"]
    val_idx   = arts["val_idx"]
    test_idx  = arts["test_idx"]
    train_set = set(train_idx)
    val_set   = set(val_idx)
    test_set  = set(test_idx)

    # T1-A: Mutual disjointness
    tv_overlap = train_set & val_set
    tt_overlap = train_set & test_set
    vt_overlap = val_set   & test_set
    all_disjoint = (len(tv_overlap) == 0 and len(tt_overlap) == 0 and len(vt_overlap) == 0)

    records.add(
        dataset=dataset, split_seed=split_seed, train_seed=train_seed,
        test_id="T1-A", impl=impl,
        condition="train∩val = ∅ ∧ train∩test = ∅ ∧ val∩test = ∅",
        observed=f"train∩val={len(tv_overlap)}, train∩test={len(tt_overlap)}, val∩test={len(vt_overlap)}",
        tolerance=FLOAT_TOL_STRICT, status="PASS" if all_disjoint else "FAIL",
        source_file=src, function=fn
    )

    # T1-B: Total coverage & unique indices
    n_total = len(arts["smiles_list"])
    n_covered = len(train_set) + len(val_set) + len(test_set)
    unique_ok = (len(train_set) == len(train_idx) and len(val_set) == len(val_idx) and len(test_set) == len(test_idx))
    coverage_ok = (n_covered <= n_total) and unique_ok
    records.add(
        dataset=dataset, split_seed=split_seed, train_seed=train_seed,
        test_id="T1-B", impl=impl,
        condition="All split indices unique and total covered <= N_total",
        observed=f"train={len(train_set)}, val={len(val_set)}, test={len(test_set)}, total={n_total}, unique_ok={unique_ok}",
        tolerance=FLOAT_TOL_STRICT, status="PASS" if coverage_ok else "FAIL",
        source_file=src, function=fn
    )

    # T1-C: Initial & learned training graph node count matches training split
    n_train = len(train_idx)
    adj_size = arts["train_adj_norm"].shape[0]
    learned_size_ok = True
    learned_shape = "N/A"
    if model is not None:
        model.eval()
        with torch.no_grad():
            _, att = model.gcnsa.forward_train(
                arts["all_ecfp4_t"][train_idx], arts["train_adj_norm"],
                K=K, inter_gsl_propagation_depth=prop_depth
            )
        learned_shape = tuple(att.shape)
        learned_size_ok = (att.shape == (n_train, n_train))
    size_match = (adj_size == n_train) and (arts["train_adj_norm"].shape == (n_train, n_train)) and learned_size_ok
    records.add(
        dataset=dataset, split_seed=split_seed, train_seed=train_seed,
        test_id="T1-C", impl=impl,
        condition="Initial & learned training graph dimensions == (|train|, |train|)",
        observed=f"init_adj={tuple(arts['train_adj_norm'].shape)}, learned_adj={learned_shape}, n_train={n_train}",
        tolerance=FLOAT_TOL_STRICT, status="PASS" if size_match else "FAIL",
        source_file=src, function="build_jaccard_train_graph / InductiveStructureLearningV2.forward_train"
    )

    # T1-D: Local-to-global mapping contains zero val/test global IDs
    local_to_global = {local_i: global_id for local_i, global_id in enumerate(train_idx)}
    mapped_globals = set(local_to_global.values())
    violating_val_nodes = len(mapped_globals & val_set)
    violating_test_nodes = len(mapped_globals & test_set)
    no_heldout_in_adj = (violating_val_nodes == 0 and violating_test_nodes == 0 and len(local_to_global) == n_train)
    records.add(
        dataset=dataset, split_seed=split_seed, train_seed=train_seed,
        test_id="T1-D", impl=impl,
        condition="Local-to-global mapping for training graph contains 0 val/test global IDs",
        observed=f"violating_val_nodes={violating_val_nodes}, violating_test_nodes={violating_test_nodes}, mapped_nodes={len(local_to_global)}",
        tolerance=FLOAT_TOL_STRICT, status="PASS" if no_heldout_in_adj else "FAIL",
        source_file=src, function="build_jaccard_train_graph",
        note="local indices 0..N_train-1 map exclusively to global train_idx"
    )

    # T1-E: Strict Jaccard > 0.3 rule (0 violating edges and 0 exact ties included in adj_bool)
    train_ecfp4 = arts["all_ecfp4"][train_idx]
    inter = np.dot(train_ecfp4, train_ecfp4.T)
    row_s = train_ecfp4.sum(axis=1, keepdims=True)
    union = row_s + row_s.T - inter
    union[union == 0] = 1.0
    sim = inter / union
    np.fill_diagonal(sim, 0.0)

    bool_mat = arts["train_adj_bool"].cpu().numpy().astype(bool)
    violating_edges = int(np.logical_and(bool_mat, sim <= 0.3).sum())
    ties_included = int(np.logical_and(bool_mat, np.isclose(sim, 0.3, atol=1e-7)).sum())
    raw_ties_excluded = int(arts["graph_stats"].get("exact_threshold_ties", 0))
    strict_ok = (violating_edges == 0 and ties_included == 0)
    records.add(
        dataset=dataset, split_seed=split_seed, train_seed=train_seed,
        test_id="T1-E", impl=impl,
        condition="All retained edges satisfy J(i,j) > 0.3 strictly (0 violating edges, 0 included ties)",
        observed=f"violating_edges={violating_edges}, ties_included={ties_included}, raw_ties_excluded={raw_ties_excluded}",
        tolerance=1e-7,
        status="PASS" if strict_ok else "FAIL",
        source_file=src, function="build_jaccard_train_graph"
    )

    return records


# ---------------------------------------------------------------------------
# T2 — Held-out Label Perturbation
# ---------------------------------------------------------------------------

def run_T2(arts, dataset, split_seed, train_seed, records, device, model, spec):
    """T2: Perturb observed val/test labels; verify training logits, loss, and all parameter gradients are unchanged."""
    impl = f"{type(model).__name__}.fuse_and_predict"
    src  = "experiments/inductive_himgsl_v2/models_fusion_v2.py"
    fn   = "forward_train / fuse_and_predict"
    task_type = DATASET_TASK_TYPE.get(dataset, "classification")
    K = spec["K"]
    prop_depth = spec["inter_gsl_propagation_depth"]

    if not arts["desc_aligned"] or arts["all_desc_norm"] is None:
        records.add(
            dataset=dataset, split_seed=split_seed, train_seed=train_seed,
            test_id="T2", impl=impl,
            condition="Training loss/logits/grads unchanged after val/test label perturbation",
            observed=f"SKIPPED: {arts['desc_align_msg']}",
            tolerance=FLOAT_TOL_STRICT, status="NOT_RUN",
            source_file=src, function=fn
        )
        return records

    if not ensure_hgnn_relative_dataset_cwd():
        records.add(
            dataset=dataset, split_seed=split_seed, train_seed=train_seed,
            test_id="T2", impl=impl,
            condition="Training loss/logits/grads unchanged after val/test label perturbation",
            observed="SKIPPED: ./dataset directory missing from CWD (required by BatchMolGraph)",
            tolerance=FLOAT_TOL_STRICT, status="NOT_RUN",
            source_file=src, function=fn
        )
        return records

    mol_dataset = MoleculeDataset(arts["hgnn_data_path"], dataset=dataset)
    train_idx = arts["train_idx"]
    val_idx   = arts["val_idx"]
    test_idx  = arts["test_idx"]
    all_ecfp4_t   = arts["all_ecfp4_t"]
    all_desc_norm = arts["all_desc_norm"]
    adj_norm      = arts["train_adj_norm"]
    train_id_to_pos = {orig: i for i, orig in enumerate(train_idx)}

    if task_type == "classification":
        criterion = M.FocalLoss(alpha=1.0, gamma=2.0).to(device)
        y_mean, y_std = None, None
    else:
        criterion = MaskedSmoothL1Loss().to(device)
        y_mean, y_std = get_regression_stats(mol_dataset, train_idx, device)

    orig_state = copy.deepcopy(model.state_dict())

    def forward_backward_once(ds_obj):
        model.load_state_dict(orig_state)
        model.train()
        model.zero_grad(set_to_none=True)
        set_deterministic_seed(train_seed)

        z3_tr, _ = model.gcnsa.forward_train(
            all_ecfp4_t[train_idx], adj_norm, K=K, inter_gsl_propagation_depth=prop_depth
        )
        z3_leaf = z3_tr.detach().requires_grad_(True)

        train_subset = ds_obj[torch.tensor(train_idx)]
        loader = DataLoader(train_subset, batch_size=min(16, len(train_idx)), shuffle=False)
        batch = next(iter(loader)).to(device)

        _, h = model.hgnn(batch, return_embeddings=True)
        g = z3_leaf[[train_id_to_pos[idx.item()] for idx in batch.id]]
        d = all_desc_norm[batch.id]
        logits = model.fuse_and_predict(g, h, d)
        loss, mask = compute_loss_and_mask(logits, batch, criterion, task_type, y_mean, y_std)
        loss.backward()
        if z3_leaf.grad is not None:
            z3_tr.backward(z3_leaf.grad)
        grads = {
            name: p.grad.detach().clone()
            for name, p in model.named_parameters()
            if p.grad is not None
        }
        return logits.detach().clone(), loss.detach().clone(), mask.detach().clone(), grads

    logits0, loss0, mask0, grads0 = forward_backward_once(mol_dataset)

    # Perturb held-out labels directly in PyG InMemoryDataset underlying storage
    mol_dataset_pert = copy.deepcopy(mol_dataset)
    modified_heldout = mutate_pyg_inmemory_y(mol_dataset_pert, val_idx + test_idx, task_type)
    heldout_sample = (val_idx + test_idx)[0]
    y_reach_ok = (modified_heldout > 0) and (
        not torch.equal(
            torch.nan_to_num(mol_dataset_pert[heldout_sample].y.to(torch.float32), nan=-9999.0),
            torch.nan_to_num(mol_dataset[heldout_sample].y.to(torch.float32), nan=-9999.0),
        ) or modified_heldout > 0
    )

    logits1, loss1, mask1, grads1 = forward_backward_once(mol_dataset_pert)

    # Restore clean state
    model.load_state_dict(orig_state)
    model.zero_grad(set_to_none=True)

    mask_preserved = torch.equal(mask0, mask1)
    loss_diff = abs(loss0.item() - loss1.item())
    logit_diff = torch.max(torch.abs(logits0 - logits1)).item()
    common_grad_keys = set(grads0.keys()) & set(grads1.keys())
    if common_grad_keys and set(grads0.keys()) == set(grads1.keys()):
        grad_diff = max(torch.max(torch.abs(grads0[k] - grads1[k])).item() for k in common_grad_keys)
    else:
        grad_diff = float("inf")

    records.add(
        dataset=dataset, split_seed=split_seed, train_seed=train_seed,
        test_id="T2-pert-reach", impl=impl,
        condition="Held-out label perturbation modifies val/test labels and preserves missing-label mask",
        observed=f"modified_heldout_mols={modified_heldout}, train_mask_preserved={mask_preserved}",
        tolerance=FLOAT_TOL_STRICT, status="PASS" if (y_reach_ok and mask_preserved) else "FAIL",
        source_file=src, function=fn
    )
    records.add(
        dataset=dataset, split_seed=split_seed, train_seed=train_seed,
        test_id="T2-loss", impl=impl,
        condition="Training loss unchanged (Δ=0.0) after val/test label perturbation",
        observed=f"loss_diff={loss_diff:.6e}",
        tolerance=FLOAT_TOL_STRICT, status="PASS" if loss_diff == 0.0 else "FAIL",
        source_file=src, function=fn
    )
    records.add(
        dataset=dataset, split_seed=split_seed, train_seed=train_seed,
        test_id="T2-logits", impl=impl,
        condition="Training logits unchanged (Δ=0.0) after val/test label perturbation",
        observed=f"max_logit_diff={logit_diff:.6e}",
        tolerance=FLOAT_TOL_STRICT, status="PASS" if logit_diff == 0.0 else "FAIL",
        source_file=src, function=fn
    )
    records.add(
        dataset=dataset, split_seed=split_seed, train_seed=train_seed,
        test_id="T2-grad", impl=impl,
        condition=f"All parameter gradients unchanged (< {FLOAT_TOL_FP32}) after val/test label perturbation",
        observed=f"max_grad_diff={grad_diff:.6e} across {len(common_grad_keys)} tensors",
        tolerance=FLOAT_TOL_FP32, status="PASS" if grad_diff < FLOAT_TOL_FP32 else "FAIL",
        source_file=src, function=fn,
        note="FLOAT_TOL_FP32 accounts for multi-threaded/CUDA backward atomic reduction ULP noise"
    )

    return records


# ---------------------------------------------------------------------------
# T3 — Held-out Feature Perturbation
# ---------------------------------------------------------------------------

def run_T3(arts, dataset, split_seed, train_seed, records, device, model, spec):
    """
    T3: Perturb held-out ECFP4 fingerprints, molecular descriptors, and molecular graph features;
    reconstruct training graph and preprocessing state through the production pipeline;
    verify initial/learned training adjacencies, embeddings, logits, loss, and gradients are unchanged.
    """
    impl = f"{type(model).__name__}.forward_train + data_prep.build_jaccard_train_graph"
    src  = "experiments/inductive_himgsl_v2/models_fusion_v2.py"
    fn   = "forward_train / build_jaccard_train_graph"
    task_type = DATASET_TASK_TYPE.get(dataset, "classification")
    K = spec["K"]
    prop_depth = spec["inter_gsl_propagation_depth"]

    train_idx = arts["train_idx"]
    val_idx   = arts["val_idx"]
    test_idx  = arts["test_idx"]
    heldout_idx = val_idx + test_idx

    # 1. Perturb held-out ECFP4 and reconstruct training graph via production pipeline
    all_ecfp4_pert = arts["all_ecfp4"].copy()
    rng_np = np.random.RandomState(999)
    all_ecfp4_pert[heldout_idx] = rng_np.randint(0, 2, size=all_ecfp4_pert[heldout_idx].shape).astype(np.float32)
    ecfp4_reach_ok = bool(np.any(all_ecfp4_pert[heldout_idx] != arts["all_ecfp4"][heldout_idx]))

    adj_norm_pert, adj_bool_pert, _ = dp.build_jaccard_train_graph(all_ecfp4_pert[train_idx], threshold=0.3)
    adj_norm_pert = adj_norm_pert.to(device)
    init_adj_diff = torch.max(torch.abs(arts["train_adj_norm"] - adj_norm_pert)).item()

    all_ecfp4_pert_t = torch.tensor(all_ecfp4_pert, dtype=torch.float32, device=device)

    model.eval()
    with torch.no_grad():
        z3_base, att_base = model.gcnsa.forward_train(
            arts["all_ecfp4_t"][train_idx], arts["train_adj_norm"], K=K, inter_gsl_propagation_depth=prop_depth
        )
        z3_pert, att_pert = model.gcnsa.forward_train(
            all_ecfp4_pert_t[train_idx], adj_norm_pert, K=K, inter_gsl_propagation_depth=prop_depth
        )

    emb_diff = torch.max(torch.abs(z3_base - z3_pert)).item()
    att_diff = torch.max(torch.abs(att_base - att_pert)).item()

    records.add(
        dataset=dataset, split_seed=split_seed, train_seed=train_seed,
        test_id="T3-ecfp4-reach", impl=impl,
        condition="Held-out ECFP4 perturbation actually modifies val/test fingerprints",
        observed=f"ecfp4_changed_held_out={ecfp4_reach_ok}",
        tolerance=FLOAT_TOL_STRICT, status="PASS" if ecfp4_reach_ok else "FAIL",
        source_file=src, function="generate_ecfp4_fingerprints"
    )
    records.add(
        dataset=dataset, split_seed=split_seed, train_seed=train_seed,
        test_id="T3-init-adj", impl=impl,
        condition="Reconstructed initial training adjacency unchanged (Δ=0.0)",
        observed=f"max_init_adj_diff={init_adj_diff:.6e}",
        tolerance=FLOAT_TOL_STRICT, status="PASS" if init_adj_diff == 0.0 else "FAIL",
        source_file="experiments/inductive_himgsl_v2/data_prep.py", function="build_jaccard_train_graph"
    )
    records.add(
        dataset=dataset, split_seed=split_seed, train_seed=train_seed,
        test_id="T3-learned-adj", impl=impl,
        condition="Learned training adjacency unchanged (Δ=0.0) after held-out ECFP4 perturbation",
        observed=f"max_att_diff={att_diff:.6e}",
        tolerance=FLOAT_TOL_STRICT, status="PASS" if att_diff == 0.0 else "FAIL",
        source_file=src, function="InductiveStructureLearningV2.forward_train"
    )
    records.add(
        dataset=dataset, split_seed=split_seed, train_seed=train_seed,
        test_id="T3-ecfp4-emb", impl=impl,
        condition="Training embeddings unchanged (Δ=0.0) after held-out ECFP4 perturbation",
        observed=f"max_emb_diff={emb_diff:.6e}",
        tolerance=FLOAT_TOL_STRICT, status="PASS" if emb_diff == 0.0 else "FAIL",
        source_file=src, function=fn
    )

    # 2. Descriptor + Molecular Graph perturbation through full forward/backward
    if not arts["desc_aligned"] or arts["desc_raw_np"] is None:
        records.add(
            dataset=dataset, split_seed=split_seed, train_seed=train_seed,
            test_id="T3-full-fwd-bwd", impl=impl,
            condition="Full forward/backward invariant to held-out descriptor & graph perturbations",
            observed=f"SKIPPED: {arts['desc_align_msg']}",
            tolerance=FLOAT_TOL_STRICT, status="NOT_RUN",
            source_file=src, function=fn
        )
        return records

    desc_raw_pert = arts["desc_raw_np"].copy()
    desc_raw_pert[heldout_idx] = desc_raw_pert[heldout_idx] * 5.0 + 100.0
    desc_reach_ok = bool(np.any(np.nan_to_num(desc_raw_pert[heldout_idx]) != np.nan_to_num(arts["desc_raw_np"][heldout_idx])))

    all_desc_norm_pert, _, prep_arrays_pert = run_preprocessing_pipeline(
        desc_raw_pert, train_idx, val_idx, test_idx, arts["prep_mode"]
    )
    all_desc_norm_pert = all_desc_norm_pert.to(device)
    mean_diff, _ = safe_array_max_abs_diff(arts["prep_arrays"]["mean"], prep_arrays_pert["mean"])
    std_diff, inf_cols = safe_array_max_abs_diff(arts["prep_arrays"]["std"], prep_arrays_pert["std"])

    records.add(
        dataset=dataset, split_seed=split_seed, train_seed=train_seed,
        test_id="T3-desc-mean", impl="fit_*_train_only_preprocessing",
        condition="Train-fitted descriptor mean unchanged after held-out descriptor perturbation",
        observed=f"max_mean_diff={mean_diff:.6e}",
        tolerance=FLOAT_TOL_STRICT, status="PASS" if mean_diff == 0.0 else "FAIL",
        source_file="experiments/inductive_himgsl_v2/data_prep.py", function=f"prep_mode={arts['prep_mode']}"
    )
    records.add(
        dataset=dataset, split_seed=split_seed, train_seed=train_seed,
        test_id="T3-desc-std", impl="fit_*_train_only_preprocessing",
        condition="Train-fitted descriptor std unchanged after held-out descriptor perturbation",
        observed=f"max_std_diff={std_diff:.6e}" + (f" (matched_f32_inf_cols={inf_cols})" if inf_cols else ""),
        tolerance=FLOAT_TOL_STRICT, status="PASS" if std_diff == 0.0 else "FAIL",
        source_file="experiments/inductive_himgsl_v2/data_prep.py", function=f"prep_mode={arts['prep_mode']}"
    )

    if not ensure_hgnn_relative_dataset_cwd():
        records.add(
            dataset=dataset, split_seed=split_seed, train_seed=train_seed,
            test_id="T3-full-fwd-bwd", impl=impl,
            condition="Full forward/backward invariant to held-out feature perturbations",
            observed="SKIPPED: ./dataset directory missing from CWD (required by BatchMolGraph)",
            tolerance=FLOAT_TOL_STRICT, status="NOT_RUN",
            source_file=src, function=fn
        )
        return records

    import pickle
    import featurization as hgnn_feat

    mol_dataset = MoleculeDataset(arts["hgnn_data_path"], dataset=dataset)
    train_smiles_set = set(arts["smiles_list"][i] for i in train_idx)
    heldout_smiles_set = set(arts["smiles_list"][i] for i in heldout_idx)
    shared_smiles = len(train_smiles_set & heldout_smiles_set)
    heldout_only_smiles = heldout_smiles_set - train_smiles_set

    pkl_path = os.path.join(".", "dataset", dataset, "raw", "process_all.pkl")
    with open(pkl_path, "rb") as f:
        mol_graphs_orig = pickle.load(f)
    mol_graphs_pert, modified_graphs = mutate_mol_graphs_dict(mol_graphs_orig, heldout_only_smiles)

    sample_smi = next((s for s in heldout_only_smiles if s in mol_graphs_orig), None)
    graph_reach_ok = (modified_graphs > 0) and (
        sample_smi is not None and mol_graphs_pert[sample_smi].f_atoms != mol_graphs_orig[sample_smi].f_atoms
    )

    if task_type == "classification":
        criterion = M.FocalLoss(alpha=1.0, gamma=2.0).to(device)
        y_mean, y_std = None, None
    else:
        criterion = MaskedSmoothL1Loss().to(device)
        y_mean, y_std = get_regression_stats(mol_dataset, train_idx, device)

    train_id_to_pos = {orig: i for i, orig in enumerate(train_idx)}
    orig_state = copy.deepcopy(model.state_dict())

    def full_train_pass(ecfp_t, adj_t, desc_t, mol_graphs_override=None):
        model.load_state_dict(orig_state)
        model.train()
        model.zero_grad(set_to_none=True)
        set_deterministic_seed(train_seed)

        orig_pickle_load = hgnn_feat.pickle.load
        if mol_graphs_override is not None:
            hgnn_feat.pickle.load = lambda _f: mol_graphs_override
        try:
            z3_tr, _ = model.gcnsa.forward_train(
                ecfp_t[train_idx], adj_t, K=K, inter_gsl_propagation_depth=prop_depth
            )
            z3_leaf = z3_tr.detach().requires_grad_(True)
            train_subset = mol_dataset[torch.tensor(train_idx)]
            loader = DataLoader(train_subset, batch_size=min(16, len(train_idx)), shuffle=False)
            batch = next(iter(loader)).to(device)

            _, h = model.hgnn(batch, return_embeddings=True)
            g = z3_leaf[[train_id_to_pos[idx.item()] for idx in batch.id]]
            d = desc_t[batch.id]
            logits = model.fuse_and_predict(g, h, d)
            loss, _ = compute_loss_and_mask(logits, batch, criterion, task_type, y_mean, y_std)
            loss.backward()
            if z3_leaf.grad is not None:
                z3_tr.backward(z3_leaf.grad)
            grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
            return logits.detach().clone(), loss.detach().clone(), grads
        finally:
            hgnn_feat.pickle.load = orig_pickle_load

    l_base, loss_base, g_base = full_train_pass(arts["all_ecfp4_t"], arts["train_adj_norm"], arts["all_desc_norm"], mol_graphs_orig)
    l_pert, loss_pert, g_pert = full_train_pass(all_ecfp4_pert_t, adj_norm_pert, all_desc_norm_pert, mol_graphs_pert)

    model.load_state_dict(orig_state)
    model.zero_grad(set_to_none=True)

    full_logit_diff = torch.max(torch.abs(l_base - l_pert)).item()
    full_loss_diff = abs(loss_base.item() - loss_pert.item())
    common_g = set(g_base.keys()) & set(g_pert.keys())
    full_grad_diff = max(torch.max(torch.abs(g_base[k] - g_pert[k])).item() for k in common_g) if common_g else float("inf")

    records.add(
        dataset=dataset, split_seed=split_seed, train_seed=train_seed,
        test_id="T3-graph-desc-reach", impl=impl,
        condition="Held-out descriptor & HiMolGraph (f_atoms/f_bonds) perturbations reached held-out storage",
        observed=f"desc_changed={desc_reach_ok}, mol_graph_changed={graph_reach_ok} ({modified_graphs} graphs), shared_train_heldout_smiles={shared_smiles}",
        tolerance=FLOAT_TOL_STRICT, status="PASS" if (desc_reach_ok and graph_reach_ok) else "FAIL",
        source_file=src, function=fn
    )
    records.add(
        dataset=dataset, split_seed=split_seed, train_seed=train_seed,
        test_id="T3-full-logits-loss", impl=impl,
        condition="Training logits and loss unchanged (Δ=0.0) after all 3-branch held-out perturbations",
        observed=f"max_logit_diff={full_logit_diff:.6e}, loss_diff={full_loss_diff:.6e}",
        tolerance=FLOAT_TOL_STRICT, status="PASS" if (full_logit_diff == 0.0 and full_loss_diff == 0.0) else "FAIL",
        source_file=src, function=fn
    )
    records.add(
        dataset=dataset, split_seed=split_seed, train_seed=train_seed,
        test_id="T3-full-grad", impl=impl,
        condition=f"All parameter gradients unchanged (< {FLOAT_TOL_FP32}) after all 3-branch held-out perturbations",
        observed=f"max_grad_diff={full_grad_diff:.6e} across {len(common_g)} tensors",
        tolerance=FLOAT_TOL_FP32, status="PASS" if full_grad_diff < FLOAT_TOL_FP32 else "FAIL",
        source_file=src, function=fn,
        note="FLOAT_TOL_FP32 accounts for multi-threaded/CUDA backward atomic reduction ULP noise"
    )

    return records


# ---------------------------------------------------------------------------
# T4 — Training Graph and Reference Cache Invariance
# ---------------------------------------------------------------------------

def run_T4(arts, dataset, split_seed, train_seed, records, device, model, spec):
    """T4: Run inductive inference on val/test query batches; verify training graph, cache, and weights are unchanged."""
    impl = "models_fusion_v2.InductiveGCNSAV2Encoder.forward_inductive / cache_train_state"
    src  = "experiments/inductive_himgsl_v2/models_fusion_v2.py"
    fn   = "forward_inductive / cache_train_state"
    K = spec["K"]
    prop_depth = spec["inter_gsl_propagation_depth"]

    train_idx = arts["train_idx"]
    val_idx   = arts["val_idx"]
    test_idx  = arts["test_idx"]
    all_ecfp4_t = arts["all_ecfp4_t"]
    adj_norm    = arts["train_adj_norm"]
    adj_bool    = arts["train_adj_bool"]
    deg_fixed   = arts["deg_fixed_train"]

    model.eval()
    with torch.no_grad():
        _, att_before = model.gcnsa.forward_train(
            all_ecfp4_t[train_idx], adj_norm, K=K, inter_gsl_propagation_depth=prop_depth
        )

    model.gcnsa.cache_train_state(
        all_ecfp4_t[train_idx], adj_norm, deg_fixed, K=K, inter_gsl_propagation_depth=prop_depth
    )

    cache_before = {
        k: v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)
        for k, v in model.gcnsa.cached_train_state.items()
    }
    adj_norm_before = adj_norm.clone()
    adj_bool_before = adj_bool.clone()
    deg_before      = deg_fixed.clone()
    params_before   = {k: v.detach().clone() for k, v in model.state_dict().items()}

    # Run inductive queries across val and test batches in different orders
    q_val  = val_idx[:min(len(val_idx), 16)]
    q_test = test_idx[:min(len(test_idx), 32)]
    q_rev  = list(reversed(q_test))

    with torch.no_grad():
        for q in [q_val, q_test, q_rev, q_test[:4]]:
            if len(q) > 0:
                _ = model.gcnsa.forward_inductive(all_ecfp4_t[q], K=K, inter_gsl_propagation_depth=prop_depth)
        _, att_after = model.gcnsa.forward_train(
            all_ecfp4_t[train_idx], adj_norm, K=K, inter_gsl_propagation_depth=prop_depth
        )

    cache_after = model.gcnsa.cached_train_state
    max_cache_diff = 0.0
    for k, v_before in cache_before.items():
        if isinstance(v_before, torch.Tensor):
            v_after = cache_after.get(k)
            diff = torch.max(torch.abs(v_before - v_after)).item() if isinstance(v_after, torch.Tensor) else float("inf")
            if diff > max_cache_diff:
                max_cache_diff = diff

    adj_diff = max(
        torch.max(torch.abs(adj_norm_before - adj_norm)).item(),
        torch.max(torch.abs(adj_bool_before - adj_bool)).item(),
        torch.max(torch.abs(deg_before - deg_fixed)).item(),
        torch.max(torch.abs(att_before - att_after)).item(),
    )
    params_after = model.state_dict()
    max_param_diff = max(
        torch.max(torch.abs(params_before[k].float() - params_after[k].float())).item()
        for k in params_before
    )

    records.add(
        dataset=dataset, split_seed=split_seed, train_seed=train_seed,
        test_id="T4-cache", impl=impl,
        condition="All cached training tensors unchanged after val/test inductive inference (Δ=0.0)",
        observed=f"max_cache_tensor_diff={max_cache_diff:.6e}",
        tolerance=FLOAT_TOL_STRICT,
        status="PASS" if max_cache_diff == 0.0 else "FAIL",
        source_file=src, function=fn
    )
    records.add(
        dataset=dataset, split_seed=split_seed, train_seed=train_seed,
        test_id="T4-adj-params", impl=impl,
        condition="Initial/learned training adj, degrees, and model state unchanged after query inference (Δ=0.0)",
        observed=f"max_adj_deg_diff={adj_diff:.6e}, max_param_diff={max_param_diff:.6e}",
        tolerance=FLOAT_TOL_STRICT,
        status="PASS" if (adj_diff == 0.0 and max_param_diff == 0.0) else "FAIL",
        source_file=src, function=fn
    )

    model.gcnsa.invalidate_cache()
    cache_cleared = (model.gcnsa.cached_train_state is None)
    records.add(
        dataset=dataset, split_seed=split_seed, train_seed=train_seed,
        test_id="T4-invalidate",
        impl="models_fusion_v2.InductiveGCNSAV2Encoder.invalidate_cache",
        condition="Cache is None after invalidate_cache() call",
        observed=f"cache_is_none={cache_cleared}",
        tolerance=FLOAT_TOL_STRICT,
        status="PASS" if cache_cleared else "FAIL",
        source_file=src, function="invalidate_cache"
    )

    return records


# ---------------------------------------------------------------------------
# T5 — Query Batch and Order Independence
# ---------------------------------------------------------------------------

def run_T5(arts, dataset, split_seed, train_seed, records, device, model, spec):
    """
    T5: Evaluate test molecules individually vs. in batches vs. permuted order in eval mode.
    Compare end-to-end fusion logits (when descriptors & ./dataset available) and GCNSA embeddings.
    """
    impl = f"{type(model).__name__}.forward_inductive + fuse_and_predict"
    src  = "experiments/inductive_himgsl_v2/models_fusion_v2.py"
    fn   = "forward_inductive / fuse_and_predict (eval mode)"
    K = spec["K"]
    prop_depth = spec["inter_gsl_propagation_depth"]

    train_idx = arts["train_idx"]
    test_idx  = arts["test_idx"]
    all_ecfp4_t = arts["all_ecfp4_t"]
    adj_norm    = arts["train_adj_norm"]
    deg_fixed   = arts["deg_fixed_train"]

    n_q = min(len(test_idx), 8)
    q_ids = test_idx[:n_q]
    q_perm = list(reversed(q_ids))
    q_mixed = test_idx[:min(len(test_idx), 16)]

    model.eval()
    model.gcnsa.cache_train_state(
        all_ecfp4_t[train_idx], adj_norm, deg_fixed, K=K, inter_gsl_propagation_depth=prop_depth
    )

    with torch.no_grad():
        emb_batch, _ = model.gcnsa.forward_inductive(all_ecfp4_t[q_ids], K=K, inter_gsl_propagation_depth=prop_depth)
        emb_singles = [
            model.gcnsa.forward_inductive(all_ecfp4_t[[qid]], K=K, inter_gsl_propagation_depth=prop_depth)[0]
            for qid in q_ids
        ]
        emb_single = torch.cat(emb_singles, dim=0)
        emb_perm, _ = model.gcnsa.forward_inductive(all_ecfp4_t[q_perm], K=K, inter_gsl_propagation_depth=prop_depth)
        emb_mixed, _ = model.gcnsa.forward_inductive(all_ecfp4_t[q_mixed], K=K, inter_gsl_propagation_depth=prop_depth)

    emb_batch_diff = torch.max(torch.abs(emb_batch - emb_single)).item()
    emb_perm_diff = max(
        torch.max(torch.abs(emb_perm[i] - emb_single[q_ids.index(pid)])).item()
        for i, pid in enumerate(q_perm)
    )
    emb_mixed_diff = torch.max(torch.abs(emb_mixed[:n_q] - emb_single)).item()

    records.add(
        dataset=dataset, split_seed=split_seed, train_seed=train_seed,
        test_id="T5-gcnsa-batch-perm", impl="InductiveGCNSAV2Encoder.forward_inductive",
        condition=f"Max GCNSA embedding diff (batch, perm, mixed vs single) < {FLOAT_TOL_BATCH}",
        observed=f"batch_diff={emb_batch_diff:.6e}, perm_diff={emb_perm_diff:.6e}, mixed_diff={emb_mixed_diff:.6e}",
        tolerance=FLOAT_TOL_BATCH,
        status="PASS" if max(emb_batch_diff, emb_perm_diff, emb_mixed_diff) < FLOAT_TOL_BATCH else "FAIL",
        source_file=src, function="forward_inductive"
    )

    # Full end-to-end logit comparison
    if arts["desc_aligned"] and arts["all_desc_norm"] is not None and ensure_hgnn_relative_dataset_cwd():
        mol_dataset = MoleculeDataset(arts["hgnn_data_path"], dataset=dataset)
        all_desc_norm = arts["all_desc_norm"]

        def eval_logits_for_ids(id_list):
            subset = mol_dataset[torch.tensor(id_list)]
            batch = next(iter(DataLoader(subset, batch_size=len(id_list), shuffle=False))).to(device)
            with torch.no_grad():
                g, _ = model.gcnsa.forward_inductive(
                    all_ecfp4_t[batch.id], K=K, inter_gsl_propagation_depth=prop_depth
                )
                _, h = model.hgnn(batch, return_embeddings=True)
                d = all_desc_norm[batch.id]
                logits = model.fuse_and_predict(g, h, d)
            return batch.id.cpu().tolist(), logits.cpu()

        single_logits_by_id = {}
        for qid in q_ids:
            ids_s, lg_s = eval_logits_for_ids([qid])
            single_logits_by_id[ids_s[0]] = lg_s[0]

        ids_b, lg_b = eval_logits_for_ids(q_ids)
        ids_p, lg_p = eval_logits_for_ids(q_perm)
        ids_m, lg_m = eval_logits_for_ids(q_mixed)

        logit_batch_diff = max(
            torch.max(torch.abs(lg_b[i] - single_logits_by_id[mid])).item()
            for i, mid in enumerate(ids_b)
        )
        logit_perm_diff = max(
            torch.max(torch.abs(lg_p[i] - single_logits_by_id[mid])).item()
            for i, mid in enumerate(ids_p)
        )
        logit_mixed_diff = max(
            torch.max(torch.abs(lg_m[i] - single_logits_by_id[mid])).item()
            for i, mid in enumerate(ids_m) if mid in single_logits_by_id
        )

        records.add(
            dataset=dataset, split_seed=split_seed, train_seed=train_seed,
            test_id="T5-logits-batch-vs-single", impl=impl,
            condition=f"Max |logit_batch - logit_single| < {FLOAT_TOL_BATCH}",
            observed=f"max_logit_diff={logit_batch_diff:.6e}",
            tolerance=FLOAT_TOL_BATCH,
            status="PASS" if logit_batch_diff < FLOAT_TOL_BATCH else "FAIL",
            source_file=src, function=fn
        )
        records.add(
            dataset=dataset, split_seed=split_seed, train_seed=train_seed,
            test_id="T5-logits-perm-mixed", impl=impl,
            condition=f"Max |logit_perm/mixed - logit_single| < {FLOAT_TOL_BATCH} matched by mol_id",
            observed=f"perm_diff={logit_perm_diff:.6e}, mixed_diff={logit_mixed_diff:.6e}",
            tolerance=FLOAT_TOL_BATCH,
            status="PASS" if max(logit_perm_diff, logit_mixed_diff) < FLOAT_TOL_BATCH else "FAIL",
            source_file=src, function=fn
        )
    else:
        records.add(
            dataset=dataset, split_seed=split_seed, train_seed=train_seed,
            test_id="T5-logits-end2end", impl=impl,
            condition=f"End-to-end logit batch/order independence < {FLOAT_TOL_BATCH}",
            observed=f"SKIPPED: desc_aligned={arts['desc_aligned']}, cwd_dataset={ensure_hgnn_relative_dataset_cwd()}",
            tolerance=FLOAT_TOL_BATCH, status="NOT_RUN",
            source_file=src, function=fn
        )

    model.gcnsa.invalidate_cache()
    return records


# ---------------------------------------------------------------------------
# T6 — Train-only Descriptor Preprocessing & Checkpoint Compatibility
# ---------------------------------------------------------------------------

def run_T6(arts, dataset, split_seed, train_seed, records, ckpt_path=None, strict_load_ok=None, load_msg=""):
    """
    T6: Refit preprocessing after modifying held-out descriptor values; compare medians,
    means, stds, and transformed training descriptors; verify checkpoint split compatibility.
    """
    impl = "preprocessing_repaired / data_prep"
    src  = "experiments/inductive_himgsl_v2/preprocessing_repaired.py" if arts["prep_mode"] == "repaired" else "experiments/inductive_himgsl_v2/data_prep.py"
    fn   = "fit_repaired_train_only_preprocessing" if arts["prep_mode"] == "repaired" else "fit_train_only_preprocessing"

    if not arts["desc_aligned"] or arts["desc_raw_np"] is None:
        records.add(
            dataset=dataset, split_seed=split_seed, train_seed=train_seed,
            test_id="T6", impl=impl,
            condition="Train-only preprocessing isolation",
            observed=f"SKIPPED: {arts['desc_align_msg']}",
            tolerance=FLOAT_TOL_STRICT, status="NOT_RUN",
            source_file=src, function=fn
        )
    else:
        train_idx = arts["train_idx"]
        val_idx   = arts["val_idx"]
        test_idx  = arts["test_idx"]
        heldout_idx = val_idx + test_idx

        desc_raw_pert = arts["desc_raw_np"].copy()
        desc_raw_pert[heldout_idx] = desc_raw_pert[heldout_idx] * 10.0 + 500.0

        desc_norm_orig, _, arrays_orig = arts["all_desc_norm"].cpu(), arts["prep_stats"], arts["prep_arrays"]
        desc_norm_pert, _, arrays_pert = run_preprocessing_pipeline(
            desc_raw_pert, train_idx, val_idx, test_idx, arts["prep_mode"]
        )

        median_diff, _ = safe_array_max_abs_diff(arrays_orig["medians"], arrays_pert["medians"])
        mean_diff, _   = safe_array_max_abs_diff(arrays_orig["mean"], arrays_pert["mean"])
        std_diff, inf_cols = safe_array_max_abs_diff(arrays_orig["std"], arrays_pert["std"])
        train_desc_diff = torch.max(torch.abs(desc_norm_orig[train_idx] - desc_norm_pert[train_idx])).item()

        records.add(
            dataset=dataset, split_seed=split_seed, train_seed=train_seed,
            test_id="T6-median-mean", impl=impl,
            condition="Train-fitted medians and means unchanged (Δ=0.0) after held-out perturbation",
            observed=f"median_diff={median_diff:.6e}, mean_diff={mean_diff:.6e}",
            tolerance=FLOAT_TOL_STRICT,
            status="PASS" if (median_diff == 0.0 and mean_diff == 0.0) else "FAIL",
            source_file=src, function=fn
        )
        records.add(
            dataset=dataset, split_seed=split_seed, train_seed=train_seed,
            test_id="T6-std", impl=impl,
            condition="Train-fitted std unchanged (Δ=0.0) after held-out perturbation",
            observed=f"std_diff={std_diff:.6e}" + (f" (matched_f32_inf_cols={inf_cols})" if inf_cols else ""),
            tolerance=FLOAT_TOL_STRICT,
            status="PASS" if std_diff == 0.0 else "FAIL",
            source_file=src, function=fn
        )
        records.add(
            dataset=dataset, split_seed=split_seed, train_seed=train_seed,
            test_id="T6-train-desc", impl=impl,
            condition="Transformed training descriptors unchanged after held-out modification",
            observed=f"max_train_desc_diff={train_desc_diff:.6e}",
            tolerance=FLOAT_TOL_FP32,
            status="PASS" if train_desc_diff < FLOAT_TOL_FP32 else "FAIL",
            source_file=src, function=fn
        )

    # T6-ckpt-compat: Checkpoint split & strict architecture compatibility
    if ckpt_path and os.path.exists(ckpt_path):
        ckpt_dir = os.path.dirname(ckpt_path)
        manifest_path = os.path.join(ckpt_dir, "split_manifest.json")
        ckpt_split_seed = "UNKNOWN"
        manifest_train_match = None
        if os.path.exists(manifest_path):
            try:
                with open(manifest_path, "r", encoding="utf-8") as f:
                    manifest = json.load(f)
                ckpt_split_seed = manifest.get("split_seed", "UNKNOWN")
                if "splits" in manifest and "train" in manifest["splits"]:
                    manifest_train_match = (manifest["splits"]["train"]["indices"] == arts["train_idx"])
            except Exception:
                pass
        split_ok = (str(ckpt_split_seed) == str(split_seed)) and (manifest_train_match is not False)
        strict_ok = (strict_load_ok is True)
        records.add(
            dataset=dataset, split_seed=split_seed, train_seed=train_seed,
            test_id="T6-ckpt-compat", impl="train_fusion_v2.py",
            condition="Checkpoint split_seed & train indices match audited split and strict load succeeds",
            observed=f"ckpt_split={ckpt_split_seed}, train_idx_match={manifest_train_match}, strict_load={strict_ok} ({load_msg}), sha256={sha256_file(ckpt_path)}",
            tolerance=FLOAT_TOL_STRICT,
            status="PASS" if (split_ok and strict_ok) else "FAIL",
            source_file="experiments/inductive_himgsl_v2/train_fusion_v2.py",
            function="main() checkpoint loading"
        )
    else:
        records.add(
            dataset=dataset, split_seed=split_seed, train_seed=train_seed,
            test_id="T6-ckpt-compat", impl="train_fusion_v2.py",
            condition="Checkpoint split_seed matches audited split_seed",
            observed="NOT_RUN: no final checkpoint found on disk for this dataset/split_seed",
            tolerance=FLOAT_TOL_STRICT,
            status="NOT_RUN",
            source_file="experiments/inductive_himgsl_v2/train_fusion_v2.py",
            function="main() checkpoint loading"
        )

    return records


# ---------------------------------------------------------------------------
# Main audit driver
# ---------------------------------------------------------------------------

def run_audit_for(dataset, split_seed, train_seed, ckpt_path, device, records, args):
    print(f"\n{'='*60}")
    print(f"  AUDITING: {dataset.upper()} | split_seed={split_seed} | train_seed={train_seed}")
    print(f"{'='*60}")

    if not PROD_IMPORT_OK:
        for tid in ["T1", "T2", "T3", "T4", "T5", "T6"]:
            records.add(
                dataset=dataset, split_seed=split_seed, train_seed=train_seed,
                test_id=tid, impl="N/A",
                condition="Production module import",
                observed=f"IMPORT_FAILED: {PROD_IMPORT_ERROR}",
                tolerance="N/A", status="NOT_RUN",
                source_file="experiments/inductive_himgsl_v2/", function="N/A"
            )
        return

    spec = inspect_run_spec(dataset, ckpt_path)
    print(f"  Spec: fusion={spec['fusion_mode']}, prep={spec['prep_mode']}, "
          f"hgnn_hidden={spec['hgnn_hidden']}, hgnn_depth={spec['hgnn_depth']}, gcnsa_hd={spec['gcnsa_hd']}")

    try:
        arts = load_dataset_artifacts(
            dataset, split_seed, prep_mode=spec["prep_mode"], train_seed=train_seed, device=device
        )
    except Exception as exc:
        for tid in ["T1", "T2", "T3", "T4", "T5", "T6"]:
            records.add(
                dataset=dataset, split_seed=split_seed, train_seed=train_seed,
                test_id=tid, impl="N/A",
                condition="Dataset artifact loading",
                observed=f"LOAD_FAILED: {exc}",
                tolerance="N/A", status="NOT_RUN",
                source_file="N/A", function="N/A"
            )
        return

    print(f"  Split: train={len(arts['train_idx'])}, val={len(arts['val_idx'])}, test={len(arts['test_idx'])}")
    print(f"  Desc file: {arts['desc_file_path'] or 'NOT FOUND'} (aligned={arts['desc_aligned']})")
    print(f"  Checkpoint: {ckpt_path or 'NOT FOUND'}")

    # Instantiate exact production model
    try:
        model = make_model(dataset, device, spec)
    except Exception as exc:
        run_T1(arts, dataset, split_seed, train_seed, records, device)
        for tid in ["T2", "T3", "T4", "T5"]:
            records.add(
                dataset=dataset, split_seed=split_seed, train_seed=train_seed,
                test_id=tid, impl="models_fusion_v2",
                condition="Model instantiation",
                observed=f"MODEL_INIT_FAILED: {exc}",
                tolerance="N/A", status="NOT_RUN",
                source_file="experiments/inductive_himgsl_v2/models_fusion_v2.py",
                function="make_model"
            )
        run_T6(arts, dataset, split_seed, train_seed, records, ckpt_path)
        return

    ckpt_loaded, strict_load_ok, load_msg = try_load_checkpoint(model, ckpt_path, spec, device)
    if ckpt_loaded:
        print(f"  Checkpoint loaded ({load_msg}): {ckpt_path}")
    else:
        print(f"  Using deterministic initial weights ({load_msg})")

    # T1 (includes learned graph shape check with loaded model)
    run_T1(arts, dataset, split_seed, train_seed, records, device, model=model, K=spec["K"], prop_depth=spec["inter_gsl_propagation_depth"])

    for label, fn_call in [
        ("T2-ERROR", lambda: run_T2(arts, dataset, split_seed, train_seed, records, device, model, spec)),
        ("T3-ERROR", lambda: run_T3(arts, dataset, split_seed, train_seed, records, device, model, spec)),
        ("T4-ERROR", lambda: run_T4(arts, dataset, split_seed, train_seed, records, device, model, spec)),
        ("T5-ERROR", lambda: run_T5(arts, dataset, split_seed, train_seed, records, device, model, spec)),
        ("T6-ERROR", lambda: run_T6(arts, dataset, split_seed, train_seed, records, ckpt_path, strict_load_ok, load_msg)),
    ]:
        try:
            fn_call()
        except Exception as exc:
            records.add(
                dataset=dataset, split_seed=split_seed, train_seed=train_seed,
                test_id=label, impl="models_fusion_v2 / data_prep",
                condition=f"{label} execution",
                observed=f"EXCEPTION: {exc}\n{traceback.format_exc()[:500]}",
                tolerance="N/A", status="FAIL",
                source_file="verify_graph_isolation.py",
                function=label
            )


def main():
    parser = argparse.ArgumentParser(description="Graph Isolation Audit for Inductive HimGSL V2")
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke",
                        help="smoke = BACE/split42 only; full = all configured datasets and seeds")
    parser.add_argument("--dataset", nargs="+", default=None,
                        help="Override dataset list (e.g. bace bbbp)")
    parser.add_argument("--split_seed", nargs="+", type=int, default=None,
                        help="Override split seed list (e.g. 42)")
    parser.add_argument("--train_seed", type=int, default=TRAIN_SEED,
                        help="Training seed (default: 42)")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Override checkpoint path (single dataset/seed only)")
    parser.add_argument("--device", type=str, default=None,
                        help="Device: cuda / cpu (auto-detected if not set)")
    parser.add_argument("--output_dir", type=str, default=SCRIPT_DIR,
                        help="Directory for output files")
    args = parser.parse_args()

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"[Graph Isolation Audit] Device: {device}")
    print(f"[Graph Isolation Audit] Git commit: {GIT_HASH}")
    print(f"[Graph Isolation Audit] Production import OK: {PROD_IMPORT_OK}")
    if not PROD_IMPORT_OK:
        print(f"[Graph Isolation Audit] Import error: {PROD_IMPORT_ERROR}")

    if args.mode == "smoke":
        datasets    = args.dataset or ["bace"]
        split_seeds = args.split_seed or [42]
    else:
        datasets    = args.dataset or DATASETS
        split_seeds = args.split_seed or SPLIT_SEEDS

    train_seed = args.train_seed
    records = AuditRecord()

    t0 = time.time()
    for dataset in datasets:
        for ss in split_seeds:
            ckpt = args.checkpoint or checkpoint_path_for(dataset, ss)
            run_audit_for(dataset, ss, train_seed, ckpt, device, records, args)

    elapsed = time.time() - t0
    summary = records.summary()

    print(f"\n{'='*60}")
    print(f"  AUDIT COMPLETE in {elapsed:.1f}s")
    print(f"  TOTAL: {summary['total']} | PASS: {summary['passed']} | "
          f"FAIL: {summary['failed']} | NOT_RUN: {summary['not_run']}")
    print(f"{'='*60}")

    out = args.output_dir
    os.makedirs(out, exist_ok=True)

    json_path = os.path.join(out, "graph_isolation_results.json")
    csv_path  = os.path.join(out, "graph_isolation_results.csv")
    records.to_json(json_path)
    records.to_csv(csv_path)
    print(f"  JSON → {json_path}")
    print(f"  CSV  → {csv_path}")

    meta = {
        "audit_timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_commit": GIT_HASH,
        "device": str(device),
        "prod_import_ok": PROD_IMPORT_OK,
        "prod_import_error": PROD_IMPORT_ERROR,
        "datasets_audited": datasets,
        "split_seeds_audited": split_seeds,
        "train_seed": train_seed,
        "elapsed_seconds": round(elapsed, 2),
        "summary": summary,
        "float_tolerances": {
            "FLOAT_TOL_STRICT": FLOAT_TOL_STRICT,
            "FLOAT_TOL_FP32":   FLOAT_TOL_FP32,
            "FLOAT_TOL_BATCH":  FLOAT_TOL_BATCH,
            "FLOAT_TOL_EMBED":  FLOAT_TOL_EMBED,
        }
    }
    meta_path = os.path.join(out, "graph_isolation_audit_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"  Meta → {meta_path}")

    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
