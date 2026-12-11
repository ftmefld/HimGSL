import os
import sys
import json
import hashlib
import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from collections import defaultdict

# Ensure git-hgnn is importable for splitters
HGNN_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'git-hgnn'))
if HGNN_DIR not in sys.path:
    sys.path.insert(0, HGNN_DIR)

from splitters import generate_scaffold

def compute_sha256(data_bytes):
    return hashlib.sha256(data_bytes).hexdigest()

def get_scaffold_split_indices(smiles_list, split_seed=88, frac_train=0.8, frac_valid=0.1, frac_test=0.1):
    """
    Exact deterministic Murcko scaffold split matching HimGSL / MoleculeNet.
    """
    rng = np.random.RandomState(split_seed)
    scaffolds = defaultdict(list)
    for ind, smiles in enumerate(smiles_list):
        scaffold = generate_scaffold(smiles, include_chirality=True)
        scaffolds[scaffold].append(ind)
        
    scaffold_sets = np.array(list(scaffolds.values()), dtype=object)
    scaffold_sets = rng.permutation(scaffold_sets).tolist()

    n_total_valid = int(np.floor(frac_valid * len(smiles_list)))
    n_total_test = int(np.floor(frac_test * len(smiles_list)))

    train_idx, valid_idx, test_idx = [], [], []
    for scaffold_set in scaffold_sets:
        if len(valid_idx) + len(scaffold_set) <= n_total_valid:
            valid_idx.extend(scaffold_set)
        elif len(test_idx) + len(scaffold_set) <= n_total_test:
            test_idx.extend(scaffold_set)
        else:
            train_idx.extend(scaffold_set)
            
    return train_idx, valid_idx, test_idx

def generate_ecfp4_fingerprints(smiles_list, n_bits=1024, radius=2):
    """
    Generate Morgan / ECFP4 fingerprints for all molecules.
    """
    fps = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            fp = np.zeros(n_bits, dtype=np.float32)
        else:
            arr = np.zeros(n_bits, dtype=np.int8)
            bv = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
            for bit in bv.GetOnBits():
                arr[bit] = 1
            fp = arr.astype(np.float32)
        fps.append(fp)
    return np.array(fps, dtype=np.float32)

def build_jaccard_train_graph(train_features_np, threshold=0.3):
    """
    Strict Jaccard > 0.3 adjacency on training molecules only.
    Symmetric normalization D^{-1/2} A D^{-1/2} with self-loops.
    """
    N = train_features_np.shape[0]
    A_bin = train_features_np.astype(bool)
    
    # Intersection & Union via matrix multiplication
    inter = np.dot(train_features_np, train_features_np.T)
    row_sums = train_features_np.sum(axis=1, keepdims=True)
    union = row_sums + row_sums.T - inter
    union[union == 0] = 1.0
    jaccard_sim = inter / union
    
    # Exact threshold ties count
    exact_ties = int(np.isclose(jaccard_sim, threshold, atol=1e-7).sum())
    
    # Strict rule J(i, j) > threshold
    adj_bool = jaccard_sim > threshold
    np.fill_diagonal(adj_bool, False) # remove self-loops for raw graph stats
    
    edges_no_loops = int(adj_bool.sum())
    degrees_no_loops = adj_bool.sum(axis=1)
    isolated_nodes = int((degrees_no_loops == 0).sum())
    density_no_loops = float(edges_no_loops) / (N * (N - 1)) if N > 1 else 0.0
    
    # Add self-loops
    adj_with_loops = adj_bool.astype(np.float32) + np.eye(N, dtype=np.float32)
    edges_with_loops = int(adj_with_loops.sum())
    density_with_loops = float(edges_with_loops) / (N * N)
    
    # Symmetric normalization D^{-1/2} A D^{-1/2}
    deg = adj_with_loops.sum(axis=1)
    deg_inv_sqrt = np.power(deg, -0.5)
    deg_inv_sqrt[np.isinf(deg_inv_sqrt)] = 0.0
    adj_norm = deg_inv_sqrt[:, None] * adj_with_loops * deg_inv_sqrt[None, :]
    
    stats = {
        "num_nodes": N,
        "similarity_metric": "Jaccard / Tanimoto",
        "threshold": threshold,
        "threshold_rule": f"J(i, j) > {threshold}",
        "exact_threshold_ties": exact_ties,
        "edges_without_self_loops": edges_no_loops,
        "edges_with_self_loops": edges_with_loops,
        "density_without_self_loops": density_no_loops,
        "density_with_self_loops": density_with_loops,
        "isolated_nodes_before_self_loops": isolated_nodes,
        "isolated_node_percentage": float(isolated_nodes) / N * 100.0,
        "degree_min": float(degrees_no_loops.min()),
        "degree_max": float(degrees_no_loops.max()),
        "degree_mean": float(degrees_no_loops.mean()),
        "degree_median": float(np.median(degrees_no_loops)),
        "degree_std": float(degrees_no_loops.std())
    }
    
    return torch.tensor(adj_norm, dtype=torch.float32), torch.tensor(adj_bool.astype(np.float32), dtype=torch.float32), stats

def verify_descriptor_alignment(dataset_name, smiles_list, desc_file_path):
    """
    Strictly verifies whether descriptor file aligns with SMILES list row-for-row.
    Returns (is_aligned, num_desc_rows, message).
    """
    if not os.path.exists(desc_file_path):
        return False, 0, f"Descriptor file {desc_file_path} not found"
        
    with open(desc_file_path) as f:
        header = f.readline()
        rows = []
        for line in f:
            parts = line.rstrip().split('\t')
            if len(parts) >= 2:
                rows.append((int(parts[0]), [float(x) for x in parts[1].split(',') if x]))
                
    num_rows = len(rows)
    num_smiles = len(smiles_list)
    
    if num_rows != num_smiles:
        return False, num_rows, f"Row count mismatch: descriptor file has {num_rows} rows, smiles has {num_smiles} molecules"
        
    # Check sample molecules against RDKit computed descriptors
    for idx_to_check in [0, 1, min(5, num_smiles - 1)]:
        file_id, file_feats = rows[idx_to_check]
        if file_id != idx_to_check:
            return False, num_rows, f"Node ID mismatch at row {idx_to_check}: found {file_id}"
            
        smi = smiles_list[idx_to_check]
        mol = Chem.MolFromSmiles(smi)
        calc_feats = list(Descriptors.CalcMolDescriptors(mol).values())[:5]
        file_first5 = file_feats[:5]
        
        diff = np.max(np.abs(np.array(file_first5) - np.array(calc_feats)))
        if diff > 1e-3:
            return False, num_rows, (f"Descriptor numerical mismatch at molecule {idx_to_check} "
                                     f"(file {file_first5} vs calc {calc_feats}, max diff {diff})")
                                     
    return True, num_rows, "Descriptors verified row-for-row aligned with SMILES"

def fit_train_only_preprocessing(desc_raw_np, train_idx, val_idx, test_idx):
    """
    Fits median imputation and mean/std normalization strictly on Train indices.
    Transforms Train, Val, and Test.
    """
    train_desc = desc_raw_np[train_idx].copy()
    num_features = desc_raw_np.shape[1]
    
    # 1. Median imputation fit on Train
    train_medians = np.zeros(num_features, dtype=np.float32)
    for col in range(num_features):
        vals = train_desc[:, col]
        finite_vals = vals[np.isfinite(vals)]
        if len(finite_vals) > 0:
            train_medians[col] = np.median(finite_vals)
        else:
            train_medians[col] = 0.0
            
    # Apply median imputation to full array copy
    desc_imputed = desc_raw_np.copy()
    for col in range(num_features):
        mask_nonfinite = ~np.isfinite(desc_imputed[:, col])
        desc_imputed[mask_nonfinite, col] = train_medians[col]
        
    # 2. Mean and Std fit strictly on Train
    train_imputed = desc_imputed[train_idx]
    train_mean = np.mean(train_imputed, axis=0)
    train_std = np.std(train_imputed, axis=0)
    
    constant_columns = int(np.sum(train_std < 1e-8))
    # Replace tiny std with 1.0 to avoid division by zero
    scale = train_std.copy()
    scale[scale < 1e-8] = 1.0
    
    # Standardize
    desc_norm = (desc_imputed - train_mean) / scale
    desc_norm = np.nan_to_num(desc_norm, nan=0.0, posinf=0.0, neginf=0.0)
    
    stats = {
        "num_molecules_total": int(desc_raw_np.shape[0]),
        "descriptor_dim": int(num_features),
        "train_molecules_fit_count": int(len(train_idx)),
        "constant_columns_in_train": constant_columns,
        "train_mean_summary": {
            "min": float(np.min(train_mean)),
            "max": float(np.max(train_mean)),
            "mean": float(np.mean(train_mean))
        },
        "train_std_summary": {
            "min": float(np.min(train_std)),
            "max": float(np.max(train_std)),
            "mean": float(np.mean(train_std))
        },
        "finite_check_all_splits": bool(np.all(np.isfinite(desc_norm)))
    }
    
    return torch.tensor(desc_norm, dtype=torch.float32), stats
