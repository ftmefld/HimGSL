import hashlib
import json
import os
import sys
import numpy as np
import pandas as pd
import torch

DATASET_CONFIGS = {
    'bbbp': {
        'task_type': 'classification',
        'raw_name': 'bbbp',
        'tvt_dir': 'bbbptvt88',
        'metric': 'roc_auc'
    },
    'bace': {
        'task_type': 'classification',
        'raw_name': 'bace',
        'tvt_dir': 'bacetvt88',
        'metric': 'roc_auc'
    },
    'clintox': {
        'task_type': 'classification',
        'raw_name': 'clintox',
        'tvt_dir': 'clintoxtvt88',
        'metric': 'roc_auc'
    },
    'sider': {
        'task_type': 'classification',
        'raw_name': 'sider',
        'tvt_dir': 'sidertvt88',
        'metric': 'roc_auc'
    },
    'esol': {
        'task_type': 'regression',
        'raw_name': 'esol',
        'tvt_dir': 'esoltvt88',
        'metric': 'rmse'
    },
    'freesolv': {
        'task_type': 'regression',
        'raw_name': 'freesolv',
        'tvt_dir': 'freesolvtvt88',
        'metric': 'rmse'
    },
    'lipophilicity': {
        'task_type': 'regression',
        'raw_name': 'lipophilicity',
        'tvt_dir': 'lipophilicitytvt88',
        'metric': 'rmse'
    },
    'lipop': {
        'task_type': 'regression',
        'raw_name': 'lipophilicity',
        'tvt_dir': 'lipophilicitytvt88',
        'metric': 'rmse'
    },
    'tox21': {
        'task_type': 'classification',
        'raw_name': 'tox21',
        'tvt_dir': 'tox21tvt88',
        'metric': 'roc_auc'
    }
}


def compute_jaccard_similarity(X1: torch.Tensor, X2: torch.Tensor = None) -> torch.Tensor:
    """
    Computes pairwise binary Jaccard / Tanimoto similarity:
    J(i, j) = |FP_i ∩ FP_j| / |FP_i ∪ FP_j| = (x_i · x_j) / (|x_i| + |x_j| - x_i · x_j)
    """
    if X2 is None:
        X2 = X1
    inter = torch.mm(X1, X2.t())
    counts1 = X1.sum(dim=1, keepdim=True)
    counts2 = X2.sum(dim=1, keepdim=True).t()
    denom = (counts1 + counts2 - inter).clamp(min=1e-8)
    jaccard = inter / denom
    return jaccard


def build_jaccard_graph(
    X_train: torch.Tensor,
    threshold: float = 0.3,
    strict_inequality: bool = True
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """
    Constructs the fixed molecular relation graph STRICTLY on training molecules.
    Follows the manuscript's strict edge retention rule: J(i, j) > threshold.
    Returns:
      adj_norm: [N_tr, N_tr] symmetrically normalized adjacency with self-loops
      deg_raw: [N_tr] degree vector before normalization (including self-loops)
      stats: graph topology statistics dictionary
    """
    N_tr = X_train.size(0)
    device = X_train.device

    jaccard = compute_jaccard_similarity(X_train)

    if strict_inequality:
        adj_raw = (jaccard > threshold).float()
    else:
        adj_raw = (jaccard >= threshold).float()

    # Isolated count and edge stats before self-loops
    adj_no_self = adj_raw.clone()
    adj_no_self.fill_diagonal_(0.0)
    edges_no_self = int(adj_no_self.sum().item())
    deg_no_self = adj_no_self.sum(dim=1)
    isolated_nodes = int((deg_no_self == 0.0).sum().item())

    # Ties count
    adj_ge = (jaccard >= threshold).float()
    adj_ge.fill_diagonal_(0.0)
    ties_count = int((adj_ge.sum() - adj_no_self.sum()).item())

    # Add self-loops
    adj_self = adj_raw.clone()
    adj_self.fill_diagonal_(1.0)
    edges_with_self = int(adj_self.sum().item())

    # Degrees including self-loop
    deg = adj_self.sum(dim=1)  # Every node has deg >= 1
    deg_inv_sqrt = torch.pow(deg.clamp(min=1e-8), -0.5)
    deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
    adj_norm = deg_inv_sqrt.unsqueeze(1) * adj_self * deg_inv_sqrt.unsqueeze(0)
    adj_norm[torch.isnan(adj_norm)] = 0.0

    density_no_self = edges_no_self / float(N_tr * (N_tr - 1)) if N_tr > 1 else 0.0
    density_with_self = edges_with_self / float(N_tr * N_tr)

    stats = {
        'num_nodes': N_tr,
        'similarity_metric': 'Jaccard / Tanimoto',
        'threshold': threshold,
        'threshold_rule': 'J(i, j) > 0.3' if strict_inequality else 'J(i, j) >= 0.3',
        'exact_threshold_ties': ties_count,
        'edges_without_self_loops': edges_no_self,
        'edges_with_self_loops': edges_with_self,
        'density_without_self_loops': density_no_self,
        'density_with_self_loops': density_with_self,
        'isolated_nodes_before_self_loops': isolated_nodes,
        'isolated_node_percentage': (isolated_nodes / N_tr) * 100.0,
        'degree_min': float(deg_no_self.min().item()),
        'degree_max': float(deg_no_self.max().item()),
        'degree_mean': float(deg_no_self.mean().item()),
        'degree_median': float(deg_no_self.median().item()),
        'degree_std': float(deg_no_self.std().item())
    }

    return adj_norm, deg, stats


def load_dataset_inductive_v2(
    dataset_name: str,
    split_seed: int = 88,
    jaccard_threshold: float = 0.3,
    output_dir: str = None,
    device: torch.device = torch.device('cpu')
) -> dict:
    """
    Loads dataset with verified Murcko scaffold split (split_seed, 80/10/10).
    Constructs relation graph using Jaccard/Tanimoto > 0.3 STRICTLY on training molecules.
    Fits target standardization (regression) strictly on training molecules.
    """
    d_lower = dataset_name.lower()
    if d_lower not in DATASET_CONFIGS:
        raise ValueError(f"Unknown dataset '{dataset_name}'. Supported: {list(DATASET_CONFIGS.keys())}")

    cfg = DATASET_CONFIGS[d_lower]
    task_type = cfg['task_type']

    node_file = os.path.join('git-gcnsa-ecfp', 'new_data', cfg['raw_name'], 'out1_node_feature_label.txt')
    smiles_file = os.path.join('git-hgnn', 'dataset', cfg['raw_name'], 'processed', 'smiles.csv')
    tvt_path = os.path.join('..', 'FHGNN_woFP', f"{cfg['raw_name']}tvt{split_seed}")

    # Load SMILES
    df_smiles = pd.read_csv(smiles_file, header=None, names=['smiles'])
    smiles_list = df_smiles['smiles'].tolist()

    if os.path.exists(os.path.join(tvt_path, 'train_idx.txt')):
        with open(os.path.join(tvt_path, 'train_idx.txt'), 'r') as f:
            train_idx = [int(x) for x in f.read().strip().split(',') if x.strip()]
        with open(os.path.join(tvt_path, 'val_idx.txt'), 'r') as f:
            val_idx = [int(x) for x in f.read().strip().split(',') if x.strip()]
        with open(os.path.join(tvt_path, 'test_idx.txt'), 'r') as f:
            test_idx = [int(x) for x in f.read().strip().split(',') if x.strip()]
    else:
        # Dynamically compute deterministic Murcko scaffold split for this split_seed
        curr_dir = os.path.dirname(os.path.abspath(__file__))
        fusion_dir = os.path.abspath(os.path.join(curr_dir, '..', 'inductive_himgsl_v2'))
        if fusion_dir not in sys.path:
            sys.path.insert(0, fusion_dir)
        import data_prep
        train_idx, val_idx, test_idx = data_prep.get_scaffold_split_indices(smiles_list, split_seed=split_seed)

    # Verify disjointness
    s_tr, s_va, s_te = set(train_idx), set(val_idx), set(test_idx)
    assert len(s_tr & s_va) == 0, f"Train and Val overlap in {dataset_name}!"
    assert len(s_tr & s_te) == 0, f"Train and Test overlap in {dataset_name}!"
    assert len(s_va & s_te) == 0, f"Val and Test overlap in {dataset_name}!"

    # Load Features and Labels
    feats = []
    labels = []
    with open(node_file, 'r') as f:
        header = f.readline().strip().split('\t')
        task_names = header[2:]
        for line in f:
            parts = line.strip().split('\t')
            feat_arr = np.array(parts[1].split(','), dtype=np.float32)
            lbl_vals = [float(x) for x in parts[2:]]
            feats.append(feat_arr)
            labels.append(lbl_vals)

    X_all = torch.tensor(np.array(feats), dtype=torch.float32)
    y_all = torch.tensor(np.array(labels), dtype=torch.float32)

    assert len(X_all) == len(train_idx) + len(val_idx) + len(test_idx), (
        f"Row count mismatch in {dataset_name}: {len(X_all)} != {len(train_idx) + len(val_idx) + len(test_idx)}"
    )

    train_idx_t = torch.tensor(train_idx, dtype=torch.long)
    val_idx_t = torch.tensor(val_idx, dtype=torch.long)
    test_idx_t = torch.tensor(test_idx, dtype=torch.long)

    X_train = X_all[train_idx_t]
    y_train = y_all[train_idx_t]

    X_val = X_all[val_idx_t]
    y_val = y_all[val_idx_t]

    X_test = X_all[test_idx_t]
    y_test = y_all[test_idx_t]

    # Target normalization for regression (fitted STRICTLY on training split)
    y_mean = None
    y_std = None
    y_train_target = y_train
    y_val_target = y_val
    y_test_target = y_test

    if task_type == 'regression':
        y_mean = y_train.mean(dim=0, keepdim=True)
        y_std = y_train.std(dim=0, keepdim=True)
        y_std = torch.where(y_std == 0.0, torch.ones_like(y_std), y_std)
        y_train_target = (y_train - y_mean) / y_std
        y_val_target = (y_val - y_mean) / y_std
        y_test_target = (y_test - y_mean) / y_std

    # Build Fixed Relation Graph STRICTLY on Training Molecules with Jaccard > 0.3
    adj_train_norm, deg_train_self, graph_stats = build_jaccard_graph(
        X_train,
        threshold=jaccard_threshold,
        strict_inequality=True
    )

    manifest = {
        'dataset': dataset_name.upper(),
        'task_type': task_type,
        'num_tasks': y_all.size(1),
        'task_names': task_names,
        'split_seed': split_seed,
        'split_ratio': '80/10/10',
        'fingerprint': 'ECFP4',
        'nBits': 1024,
        'radius': 2,
        'graph_similarity': 'Jaccard / Tanimoto',
        'threshold': jaccard_threshold,
        'threshold_rule': 'J(i, j) > 0.3',
        'graph_stats': graph_stats,
        'splits': {
            'train': {
                'count': len(train_idx),
                'sha256': hashlib.sha256(','.join(map(str, train_idx)).encode()).hexdigest(),
                'indices': train_idx
            },
            'val': {
                'count': len(val_idx),
                'sha256': hashlib.sha256(','.join(map(str, val_idx)).encode()).hexdigest(),
                'indices': val_idx
            },
            'test': {
                'count': len(test_idx),
                'sha256': hashlib.sha256(','.join(map(str, test_idx)).encode()).hexdigest(),
                'indices': test_idx
            }
        },
        'disjointness_verified': True
    }
    if task_type == 'regression':
        manifest['train_target_stats'] = {
            'mean': [float(v) for v in y_mean.view(-1).tolist()],
            'std': [float(v) for v in y_std.view(-1).tolist()]
        }

    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        manifest_path = os.path.join(output_dir, 'split_manifest.json')
        with open(manifest_path, 'w') as f:
            json.dump(manifest, f, indent=2)

    return {
        'dataset_name': dataset_name.upper(),
        'task_type': task_type,
        'num_tasks': y_all.size(1),
        'task_names': task_names,
        'X_all': X_all,
        'y_all': y_all,
        'train_idx': train_idx_t,
        'val_idx': val_idx_t,
        'test_idx': test_idx_t,
        'X_train': X_train.to(device),
        'y_train': y_train.to(device),
        'y_train_target': y_train_target.to(device),
        'X_val': X_val.to(device),
        'y_val': y_val.to(device),
        'y_val_target': y_val_target.to(device),
        'X_test': X_test.to(device),
        'y_test': y_test.to(device),
        'y_test_target': y_test_target.to(device),
        'y_mean': y_mean.to(device) if y_mean is not None else None,
        'y_std': y_std.to(device) if y_std is not None else None,
        'adj_train': adj_train_norm.to(device),
        'deg_train_self': deg_train_self.to(device),
        'graph_stats': graph_stats,
        'smiles_all': smiles_list,
        'manifest': manifest
    }
