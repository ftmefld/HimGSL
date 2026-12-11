import os
import sys
import time
import json
import argparse
import contextlib
import math
import tempfile
import traceback
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.loader import DataLoader
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

# Local imports
CURRENT_DIR = os.path.abspath(os.path.dirname(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

HGNN_DIR = os.path.abspath(os.path.join(CURRENT_DIR, '..', '..', 'git-hgnn'))
if HGNN_DIR not in sys.path:
    sys.path.insert(0, HGNN_DIR)

import data_prep
import models_fusion_v2 as M
from loader import MoleculeDataset


class _Tee:
    """Mirror Python stdout/stderr to a UTF-8 log, flushing on every write."""
    def __init__(self, stream, log_file):
        self.stream = stream
        self.log_file = log_file

    def write(self, text):
        self.log_file.write(text)
        self.log_file.flush()
        try:
            self.stream.write(text)
        except UnicodeEncodeError:
            encoding = getattr(self.stream, 'encoding', None) or 'utf-8'
            self.stream.write(text.encode(encoding, errors='replace').decode(encoding))
        self.stream.flush()
        return len(text)

    def flush(self):
        self.log_file.flush()
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def _json_safe(value):
    # Standard JSON: undefined metrics are null, never fabricated numeric values.
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


class TrainingRunLog:
    def __init__(self, args, task_type, primary_metric_name):
        root = os.path.abspath(args.log_dir)
        os.makedirs(root, exist_ok=True)
        # A random suffix avoids collisions even for simultaneous identical runs.
        self.directory = tempfile.mkdtemp(
            prefix=f"{args.dataset}_S{args.train_seed}_SP{args.split_seed}_", dir=root
        )
        self.config = dict(vars(args))
        self.config.update(seed=args.train_seed, task_type=task_type,
                           primary_metric=primary_metric_name, epsilon=0.9, r=3,
                           working_directory=os.getcwd(), log_dir=args.log_dir)
        self.save_config()

    def write_json(self, filename, record):
        path = os.path.join(self.directory, filename)
        temp_path = path + '.tmp'
        with open(temp_path, 'w', encoding='utf-8') as f:
            json.dump(_json_safe(record), f, indent=2, allow_nan=False)
            f.write('\n')
        os.replace(temp_path, path)

    def save_config(self):
        keys = ['dataset', 'batch_size', 'K', 'gcnsa_hd', 'epsilon', 'r',
                'hgnn_depth', 'hgnn_hidden', 'fpn_data_file', 'epochs_stage1',
                'epochs_stage2', 'lr_stage1', 'lr_stage2', 'weight_decay',
                'pretrained_gcnsa', 'pretrained_hgnn', 'seed', 'split_seed',
                'es_patience_s1', 'es_patience_s2', 'log_dir', 'working_directory']
        record = {key: self.config[key] for key in keys if key in self.config}
        record.update({key: value for key, value in self.config.items() if key not in record})
        self.write_json('config.json', record)

    def update_config(self, **values):
        self.config.update(values)
        self.save_config()



def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class MaskedSmoothL1Loss(nn.Module):
    def __init__(self, beta: float = 1.0):
        super(MaskedSmoothL1Loss, self).__init__()
        self.beta = beta

    def forward(self, inputs, targets, valid_mask):
        loss = nn.functional.smooth_l1_loss(inputs, targets, beta=self.beta, reduction='none')
        loss = torch.where(valid_mask, loss, torch.zeros_like(loss))
        return torch.sum(loss) / (torch.sum(valid_mask) + 1e-8)


class MaskedMSELoss(nn.Module):
    def __init__(self):
        super(MaskedMSELoss, self).__init__()

    def forward(self, inputs, targets, valid_mask):
        loss = nn.functional.mse_loss(inputs, targets, reduction='none')
        loss = torch.where(valid_mask, loss, torch.zeros_like(loss))
        return torch.sum(loss) / (torch.sum(valid_mask) + 1e-8)


def evaluate_dataset(
    model,
    loader,
    all_ecfp4_t,
    all_desc_norm,
    device,
    criterion,
    K=2,
    inter_gsl_propagation_depth=None,
    task_type='classification',
    y_mean=None,
    y_std=None,
    compute_loss=True,
    compute_regression_secondary=True
):
    model.eval()
    y_true_list = []
    y_scores_list = []
    total_loss = 0.0
    valid_samples = 0

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            # Inductive GCNSA query inference
            q_ecfp4 = all_ecfp4_t[batch.id]
            batch_gcnsa_embs, _ = model.gcnsa.forward_inductive(
                q_ecfp4, K=K, inter_gsl_propagation_depth=inter_gsl_propagation_depth
            )
            
            # HGNN forward pass
            _, hgnn_embs = model.hgnn(batch, return_embeddings=True)
            
            # Descriptors
            batch_desc = all_desc_norm[batch.id]
            
            # Fusion
            logits = model.fuse_and_predict(batch_gcnsa_embs, hgnn_embs, batch_desc)
            
            actual_bs = logits.shape[0]
            num_tasks = logits.shape[1]
            y = batch.y.view(actual_bs, num_tasks).to(torch.float32)

            if compute_loss:
                if task_type == 'classification':
                    is_valid = (y**2 > 0)
                    target = (y + 1) / 2
                else:
                    is_valid = ~torch.isnan(y)
                    if y_mean is not None and y_std is not None:
                        target = (y - y_mean) / (y_std + 1e-8)
                    else:
                        target = y

                loss = criterion(logits, target, is_valid)
                n_valid = torch.sum(is_valid).item()
                total_loss += loss.item() * n_valid
                valid_samples += n_valid

            y_true_list.append(y.cpu())
            y_scores_list.append(logits.cpu())

    y_true = torch.cat(y_true_list, dim=0).numpy()
    y_scores = torch.cat(y_scores_list, dim=0).numpy()
    avg_loss = (float(total_loss / valid_samples) if valid_samples > 0 else 0.0) if compute_loss else None

    if task_type == 'classification':
        # Compute ROC-AUC
        roc_list = []
        for i in range(y_true.shape[1]):
            valid_mask_i = (y_true[:, i]**2 > 0)
            yt_i = (y_true[valid_mask_i, i] + 1) / 2
            ys_i = y_scores[valid_mask_i, i]
            if np.sum(yt_i == 1) > 0 and np.sum(yt_i == 0) > 0:
                roc_list.append(roc_auc_score(yt_i, ys_i))
                
        eval_auc = float(np.mean(roc_list)) if len(roc_list) > 0 else float("nan")
        eval_dict = {'auc': eval_auc}
        return avg_loss, eval_auc, eval_dict, y_true, y_scores
    else:
        # Regression: unnormalize predictions to real scale
        if y_mean is not None and y_std is not None:
            mean_val = y_mean.item() if isinstance(y_mean, torch.Tensor) else float(y_mean)
            std_val = y_std.item() if isinstance(y_std, torch.Tensor) else float(y_std)
            preds_orig = y_scores * std_val + mean_val
        else:
            preds_orig = y_scores

        is_valid_np = ~np.isnan(y_true)
        yt_valid = y_true[is_valid_np]
        yp_valid = preds_orig[is_valid_np]

        rmse = float(np.sqrt(mean_squared_error(yt_valid, yp_valid)))
        eval_dict = {'rmse': rmse}
        if compute_regression_secondary:
            eval_dict['mae'] = float(mean_absolute_error(yt_valid, yp_valid))
            eval_dict['r2'] = float(r2_score(yt_valid, yp_valid))
        return avg_loss, rmse, eval_dict, y_true, preds_orig


def main():
    parser = argparse.ArgumentParser(description='Train Inductive HimGSL V2 (K=2)')
    parser.add_argument('--dataset', type=str, default='bace',
                        choices=['bace', 'bbbp', 'sider', 'clintox', 'freesolv', 'esol', 'lipophilicity', 'lipop', 'tox21'])
    parser.add_argument('--train_seed', type=int, default=42)
    parser.add_argument('--seed', type=int, default=None, help='Alias for train_seed')
    parser.add_argument('--split_seed', type=int, default=88)
    parser.add_argument('--K', type=int, default=2)
    parser.add_argument('--inter_gsl_propagation_depth', type=int, default=None, choices=[1, 2],
                        help='Propagation depth for both original similarity graph and learned GSL graph (1 or 2)')
    parser.add_argument('--intra_encoder', type=str, default='hierarchical',
                        choices=['hierarchical', 'flat_dmpnn', 'hierarchical_dmpnn'],
                        help='Intra-molecular graph encoder variant (hierarchical, flat_dmpnn, or hierarchical_dmpnn)')
    parser.add_argument('--dmpnn_readout', type=str, default='attention', choices=['attention', 'mean'],
                        help='Readout operation for D-MPNN variants (attention matches HGNNEncoder, mean is Chemprop standard)')
    parser.add_argument('--intra_scratch', action='store_true',
                        help='Train intra-encoder from scratch without freezing in Stage 1')
    parser.add_argument('--pretrained_intra', type=str, default='',
                        help='Path to pretrained intra-encoder checkpoint (for flat_dmpnn or hierarchical_dmpnn)')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs_stage1', type=int, default=120)
    parser.add_argument('--epochs_stage2', type=int, default=40)
    parser.add_argument('--lr_stage1', type=float, default=5e-4)
    parser.add_argument('--lr_stage2', type=float, default=5e-6)
    parser.add_argument('--weight_decay', type=float, default=0.1)
    parser.add_argument('--gcnsa_hd', type=int, default=512)
    parser.add_argument('--hgnn_hidden', type=int, default=None,
                        help='HGNN hidden size (default: 256 for freesolv, 512 for others)')
    parser.add_argument('--hgnn_depth', type=int, default=None,
                        help='HGNN message passing depth (default: 7 for sider, 5 for clintox/esol/freesolv/lipophilicity/tox21, 3 for bace/bbbp)')
    parser.add_argument('--prep_mode', type=str, default='legacy', choices=['legacy', 'repaired'],
                        help='Descriptor preprocessing mode')
    parser.add_argument('--fusion_mode', type=str, default='legacy', choices=['legacy'],
                        help='Fusion normalization mode')
    parser.add_argument('--fusion_type', type=str, default='original',
                        choices=[
                            'original', 'bilinear_no_gate', 'gate_no_bilinear',
                            'concatenation', 'weighted_sum', 'single_head_attention', 'attention'
                        ],
                        help='Fusion ablation type: original, bilinear_no_gate, gate_no_bilinear, concatenation, weighted_sum, or single_head_attention')
    parser.add_argument('--fusion_param_matched', action='store_true',
                        help='Enable parameter-matching capacity for fusion ablations')
    parser.add_argument('--loss_fn', type=str, default='default', choices=['default', 'focal', 'smooth_l1', 'mse'],
                        help='Loss function')
    parser.add_argument('--es_patience_s1', type=int, default=20)
    parser.add_argument('--es_patience_s2', type=int, default=15)
    parser.add_argument('--pretrained_gcnsa', type=str, default='', help='Path to pretrained GCNSA checkpoint')
    parser.add_argument('--pretrained_hgnn', type=str, default='', help='Path to pretrained HGNN checkpoint')
    parser.add_argument('--output_dir', type=str, default='', help='Custom output directory for results')
    parser.add_argument('--desc_file', type=str, default='', help='Path to descriptor file')
    parser.add_argument('--log_dir', type=str, default=os.path.join('training_logs', 'inductive'),
                        help='Root directory for per-run config.json and training.log')
    args = parser.parse_args()
    if args.seed is not None:
        args.train_seed = args.seed

    if args.dataset == 'lipop':
        args.dataset = 'lipophilicity'

    # Determine Task Type
    is_regression = args.dataset in ['esol', 'freesolv', 'lipophilicity']
    task_type = 'regression' if is_regression else 'classification'
    primary_metric_name = 'rmse' if is_regression else 'auc'

    # Set Architecture Defaults
    if args.hgnn_depth is None:
        args.hgnn_depth = {'sider': 7, 'clintox': 5, 'esol': 5, 'freesolv': 5, 'lipophilicity': 5, 'bace': 5, 'tox21': 5}.get(args.dataset, 3)

    if args.hgnn_hidden is None:
        args.hgnn_hidden = 256 if args.dataset == 'freesolv' else 512

    run_log = TrainingRunLog(args, task_type, primary_metric_name)
    with open(os.path.join(run_log.directory, 'training.log'), 'w', encoding='utf-8', buffering=1) as log_file:
        with contextlib.redirect_stdout(_Tee(sys.stdout, log_file)), contextlib.redirect_stderr(_Tee(sys.stderr, log_file)):
            print(f"Training logs: {run_log.directory}")
            try:
                _train(args, is_regression, task_type, primary_metric_name, run_log)
            except BaseException:
                # Preserve the real traceback in the training log.
                traceback.print_exc(file=log_file)
                raise
            finally:
                print(f"Logs saved to: {run_log.directory}")


def _train(args, is_regression, task_type, primary_metric_name, run_log):
    set_seed(args.train_seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device} | Seed: {args.train_seed} | Split Seed: {args.split_seed} | WD: {args.weight_decay}")

    if args.output_dir:
        dataset_dir = args.output_dir
    elif args.split_seed != 88:
        dataset_dir = os.path.join(CURRENT_DIR, f"{args.dataset}_split{args.split_seed}")
    else:
        dataset_dir = os.path.join(CURRENT_DIR, args.dataset)
    os.makedirs(dataset_dir, exist_ok=True)
    run_log.update_config(output_dir=os.path.abspath(dataset_dir), device=str(device))

    # 1. Load Dataset & SMILES
    print("\n[1] Loading Molecular Dataset...")
    hgnn_data_path = os.path.join(HGNN_DIR, 'dataset', args.dataset)
    dataset = MoleculeDataset(hgnn_data_path, dataset=args.dataset)
    num_tasks = int(dataset[0].y.numel())
    smiles_path = os.path.join(hgnn_data_path, 'processed', 'smiles.csv')
    smiles_list = pd.read_csv(smiles_path, header=None)[0].tolist()
    total_molecules = len(smiles_list)
    print(f"Total molecules in {args.dataset}: {total_molecules} | Tasks: {num_tasks} | HGNN depth: {args.hgnn_depth}")

    # 2. Check Descriptor Alignment
    if args.desc_file and os.path.exists(args.desc_file):
        desc_file_path = args.desc_file
    else:
        desc_corr = os.path.join(HGNN_DIR, 'dataset', f"{args.dataset}_3d_rdkit_features_corrected.txt")
        if os.path.exists(desc_corr):
            desc_file_path = desc_corr
        else:
            desc_file_path = os.path.join(HGNN_DIR, 'dataset', f"{args.dataset}_3d_rdkit_features.txt")
    run_log.update_config(fpn_data_file=os.path.abspath(desc_file_path),
                          resolved_desc_file=os.path.abspath(desc_file_path))
    is_aligned, num_desc_rows, align_msg = data_prep.verify_descriptor_alignment(args.dataset, smiles_list, desc_file_path)
    print(f"Descriptor Alignment Check: {align_msg}")

    if not is_aligned:
        print(f"\n[CRITICAL BLOCKER] ENCOUNTERED FOR {args.dataset.upper()}:")
        print(f"   {align_msg}")
        print("   Per Section 3 of Journal Revision Protocol: Silent repair via row shifting,")
        print("   padding, or truncating is strictly forbidden. Blocking training for this dataset.\n")
        
        train_idx, val_idx, test_idx = data_prep.get_scaffold_split_indices(smiles_list, split_seed=args.split_seed)
        manifest = {
            "dataset": args.dataset.upper(),
            "status": "BLOCKED_DUE_TO_DESCRIPTOR_MISALIGNMENT",
            "blocker_reason": align_msg,
            "total_molecules": total_molecules,
            "descriptor_rows": num_desc_rows,
            "split_seed": args.split_seed,
            "splits": {
                "train": {"count": len(train_idx), "indices": train_idx},
                "val": {"count": len(val_idx), "indices": val_idx},
                "test": {"count": len(test_idx), "indices": test_idx}
            }
        }
        with open(os.path.join(dataset_dir, "split_manifest.json"), "w") as f:
            json.dump(manifest, f, indent=2)
        print(f"Saved blocker manifest to {os.path.join(dataset_dir, 'split_manifest.json')}")
        return

    # 3. Create Scaffold Split
    train_idx, val_idx, test_idx = data_prep.get_scaffold_split_indices(smiles_list, split_seed=args.split_seed)
    print(f"Scaffold Split: Train={len(train_idx)}, Val={len(val_idx)}, Test={len(test_idx)}")

    # 4. Compute ECFP4 Fingerprints
    print("\n[2] Loading GCNSA Inter-Molecular Graph (Train Only)...")
    all_ecfp4 = data_prep.generate_ecfp4_fingerprints(smiles_list, n_bits=1024, radius=2)
    all_ecfp4_t = torch.tensor(all_ecfp4, dtype=torch.float32, device=device)
    train_ecfp4 = all_ecfp4[train_idx]

    # 5. Build Strict Jaccard > 0.3 Train Relation Graph
    train_adj_norm, train_adj_bool, graph_stats = data_prep.build_jaccard_train_graph(train_ecfp4, threshold=0.3)
    train_adj_norm = train_adj_norm.to(device)
    deg_fixed_train = (train_adj_bool + torch.eye(len(train_idx))).sum(dim=1).to(device)
    print(f"Train Graph Constructed: {graph_stats['num_nodes']} nodes, {graph_stats['edges_with_self_loops']} edges with self-loops")

    # 6. Fit Train-Only Preprocessing on Descriptors
    print(f"\n[2.5] Loading Secondary Fingerprints for FPN from '{desc_file_path}'...")
    print("   ➤ Normalizing RDKit 2D+3D Features (Train Only)...")
    desc_rows = []
    with open(desc_file_path) as f:
        f.readline()
        for line in f:
            parts = line.rstrip().split('\t')
            desc_rows.append([float(x) for x in parts[1].split(',') if x])

    if args.prep_mode == 'repaired':
        try:
            from preprocessing_repaired import fit_repaired_train_only_preprocessing
        except ImportError:
            repair_dir = os.path.abspath(os.path.join(CURRENT_DIR, '..', 'bbbp_fusion_repair'))
            if repair_dir not in sys.path:
                sys.path.insert(0, repair_dir)
            from preprocessing_repaired import fit_repaired_train_only_preprocessing
        desc_raw_np = np.array(desc_rows, dtype=np.float64)
        all_desc_norm, prep_stats = fit_repaired_train_only_preprocessing(desc_raw_np, train_idx, val_idx, test_idx)
    else:
        desc_raw_np = np.array(desc_rows, dtype=np.float32)
        all_desc_norm, prep_stats = data_prep.fit_train_only_preprocessing(desc_raw_np, train_idx, val_idx, test_idx)

    all_desc_norm = all_desc_norm.to(device)
    print(f"Descriptors Preprocessed ({args.prep_mode}): {prep_stats['descriptor_dim']} features (Train-only fitted)")

    with open(os.path.join(dataset_dir, "preprocessing_stats.json"), "w") as f:
        json.dump(prep_stats, f, indent=2)

    # Save Split Manifest
    manifest = {
        "dataset": args.dataset.upper(),
        "task_type": task_type,
        "status": "VERIFIED_CLEAN",
        "split_seed": args.split_seed,
        "train_seed": args.train_seed,
        "K": args.K,
        "inter_gsl_propagation_depth": args.inter_gsl_propagation_depth,
        "original_graph_propagation_depth": args.inter_gsl_propagation_depth if args.inter_gsl_propagation_depth is not None else (args.K - 1 if args.K > 1 else 0),
        "learned_graph_propagation_depth": args.inter_gsl_propagation_depth if args.inter_gsl_propagation_depth is not None else 1,
        "fingerprint": "ECFP4-1024",
        "threshold": 0.3,
        "graph_stats": graph_stats,
        "splits": {
            "train": {"count": len(train_idx), "indices": train_idx},
            "val": {"count": len(val_idx), "indices": val_idx},
            "test": {"count": len(test_idx), "indices": test_idx}
        }
    }
    with open(os.path.join(dataset_dir, "split_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    # 7. DataLoaders
    train_dataset = dataset[torch.tensor(train_idx)]
    val_dataset   = dataset[torch.tensor(val_idx)]
    test_dataset  = dataset[torch.tensor(test_idx)]

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader   = DataLoader(val_dataset,   batch_size=args.batch_size, shuffle=False)
    test_loader  = DataLoader(test_dataset,  batch_size=args.batch_size, shuffle=False)

    train_id_to_pos = {orig_id: i for i, orig_id in enumerate(train_idx)}

    # Target Normalization (Train-Only) for Regression
    y_train_mean = None
    y_train_std = None
    if is_regression:
        train_targets = []
        for b in train_dataset:
            train_targets.append(b.y.view(-1))
        train_targets_cat = torch.cat(train_targets, dim=0).to(torch.float32)
        valid_mask_train = ~torch.isnan(train_targets_cat)
        y_train_mean = train_targets_cat[valid_mask_train].mean().to(device)
        y_train_std = train_targets_cat[valid_mask_train].std().to(device)
        print(f"Target Normalization (Train-Only): Mean = {y_train_mean.item():.4f}, Std = {y_train_std.item():.4f}")

    # 8. Initialize Model
    print("\n[3] Initializing Models...")
    gcnsa = M.InductiveGCNSAV2Encoder(
        nfeat=1024, nhid=args.gcnsa_hd, dropout1=0.3, epsilon=0.9, r=3, K=args.K,
        inter_gsl_propagation_depth=args.inter_gsl_propagation_depth
    ).to(device)

    # Configurable Intra-Molecular Encoder
    if args.intra_encoder == 'flat_dmpnn':
        from flat_dmpnn import FlatDMPNN
        hgnn = FlatDMPNN(
            data_name=args.dataset, atom_fdim=89, bond_fdim=98, hidden_size=args.hgnn_hidden,
            depth=args.hgnn_depth, device=device, out_dim=num_tasks, readout=args.dmpnn_readout
        ).to(device)
    elif args.intra_encoder == 'hierarchical_dmpnn':
        from flat_dmpnn import HierarchicalDMPNN
        hgnn = HierarchicalDMPNN(
            data_name=args.dataset, atom_fdim=89, bond_fdim=98, hidden_size=args.hgnn_hidden,
            depth=args.hgnn_depth, device=device, out_dim=num_tasks, readout=args.dmpnn_readout
        ).to(device)
    else:
        hgnn = M.FHGNN(
            data_name=args.dataset, atom_fdim=89, bond_fdim=98, hidden_size=args.hgnn_hidden,
            depth=args.hgnn_depth, device=device, out_dim=num_tasks
        ).to(device)

    fpn = M.FPN(
        fp_dim=prep_stats['descriptor_dim'], hidden_dim_fpn=64, dropout_fpn=0.5
    ).to(device)
    if args.fusion_type == 'bilinear_no_gate':
        model = M.BilinearNoGateFusionV2(
            gcnsa_model=gcnsa, hgnn_model=hgnn, fpn_model=fpn,
            gcnsa_dim=args.gcnsa_hd * 2, hgnn_dim=args.hgnn_hidden, fpn_dim=64,
            out_dim=num_tasks, hidden_dim=64, dropout_rate=0.5,
            param_matched=args.fusion_param_matched
        ).to(device)
    elif args.fusion_type == 'gate_no_bilinear':
        model = M.GateNoBilinearFusionV2(
            gcnsa_model=gcnsa, hgnn_model=hgnn, fpn_model=fpn,
            gcnsa_dim=args.gcnsa_hd * 2, hgnn_dim=args.hgnn_hidden, fpn_dim=64,
            out_dim=num_tasks, hidden_dim=64, dropout_rate=0.5,
            param_matched=args.fusion_param_matched
        ).to(device)
    elif args.fusion_type == 'concatenation':
        model = M.ConcatenationFusionV2(
            gcnsa_model=gcnsa, hgnn_model=hgnn, fpn_model=fpn,
            gcnsa_dim=args.gcnsa_hd * 2, hgnn_dim=args.hgnn_hidden, fpn_dim=64,
            out_dim=num_tasks, hidden_dim=64, dropout_rate=0.5,
            param_matched=args.fusion_param_matched
        ).to(device)
    elif args.fusion_type == 'weighted_sum':
        model = M.WeightedSumFusionV2(
            gcnsa_model=gcnsa, hgnn_model=hgnn, fpn_model=fpn,
            gcnsa_dim=args.gcnsa_hd * 2, hgnn_dim=args.hgnn_hidden, fpn_dim=64,
            out_dim=num_tasks, hidden_dim=64, dropout_rate=0.5,
            param_matched=args.fusion_param_matched
        ).to(device)
    elif args.fusion_type in ('single_head_attention', 'attention'):
        model = M.AttentionFusionV2(
            gcnsa_model=gcnsa, hgnn_model=hgnn, fpn_model=fpn,
            gcnsa_dim=args.gcnsa_hd * 2, hgnn_dim=args.hgnn_hidden, fpn_dim=64,
            out_dim=num_tasks, hidden_dim=64, dropout_rate=0.5,
            param_matched=args.fusion_param_matched
        ).to(device)
    else:
        model = M.GatedBilinearTransformerFusionV2(
            gcnsa_model=gcnsa, hgnn_model=hgnn, fpn_model=fpn,
            gcnsa_dim=args.gcnsa_hd * 2, hgnn_dim=args.hgnn_hidden, fpn_dim=64,
            out_dim=num_tasks, hidden_dim=64, dropout_rate=0.5
        ).to(device)

    # 9. Load Pretrained Checkpoints
    freez_chkp_dir = os.path.abspath(os.path.join(CURRENT_DIR, '..', '..', 'git-gcnsa-ecfp', 'freez_chkp'))
    fhgnn_ckpt_dir = os.path.abspath(os.path.join(CURRENT_DIR, '..', '..', '..', 'FHGNN_woFP', 'model_checkpoints'))

    def require_split_checkpoint(path):
        expected_suffix = f"_{args.split_seed}.pth"
        if not os.path.basename(path).endswith(expected_suffix):
            raise ValueError(f"Checkpoint filename must end with {expected_suffix}: {path}")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Required pretrained checkpoint not found: {path}")
        return path

    if args.pretrained_gcnsa:
        gcnsa_ckpt_path = require_split_checkpoint(args.pretrained_gcnsa)
    else:
        gcnsa_candidates = []
        if args.gcnsa_hd == 32:
            gcnsa_candidates.extend([
                os.path.join(freez_chkp_dir, f"best_gcnsa_{args.dataset}_{args.split_seed}.pth"),
                os.path.join(freez_chkp_dir, f"best_gcnsa_{args.dataset}_hd32_{args.split_seed}.pth"),
            ])
        split_cand_gcnsa = os.path.join(CURRENT_DIR, '..', 'inductive_gcnsa_v2', f"{args.dataset}_k{args.K}_split{args.split_seed}", f"inductive_gcnsa_{args.dataset}_k{args.K}_best_{args.split_seed}.pth")
        gcnsa_candidates.append(split_cand_gcnsa)
        gcnsa_candidates.append(os.path.join(freez_chkp_dir, f"best_gcnsa_{args.dataset}_{args.split_seed}.pth"))
        if args.dataset == 'lipophilicity':
            gcnsa_candidates.extend([
                os.path.join(freez_chkp_dir, f"best_gcnsa_lipop_512_{args.split_seed}.pth"),
                os.path.join(freez_chkp_dir, f"best_gcnsa_lipop_{args.split_seed}.pth"),
                os.path.join(CURRENT_DIR, '..', 'inductive_gcnsa_v2', f"lipop_k{args.K}_split{args.split_seed}", f"inductive_gcnsa_lipop_k{args.K}_best_{args.split_seed}.pth"),
            ])
        if args.dataset == 'tox21':
            gcnsa_candidates.extend([
                os.path.join(freez_chkp_dir, f"best_gcnsa_Tox21_512hd_{args.split_seed}.pth"),
                os.path.join(freez_chkp_dir, f"best_gcnsa_Tox21_{args.split_seed}.pth"),
            ])
        if args.split_seed == 88:
            gcnsa_candidates.append(os.path.join(CURRENT_DIR, '..', 'inductive_gcnsa_v2', f"{args.dataset}_k{args.K}", f"inductive_gcnsa_{args.dataset}_k{args.K}_best_{args.split_seed}.pth"))

        gcnsa_ckpt_path = None
        for cand in gcnsa_candidates:
            if os.path.exists(cand):
                cand_st = torch.load(cand, map_location='cpu')
                if 'structurel.weight3' in cand_st and cand_st['structurel.weight3'].shape[-1] == args.gcnsa_hd:
                    gcnsa_ckpt_path = cand
                    break
        if gcnsa_ckpt_path is None:
            gcnsa_ckpt_path = next((c for c in gcnsa_candidates if os.path.exists(c)), None)
        if gcnsa_ckpt_path is None:
            raise FileNotFoundError(f"Split-matched GCNSA V2 checkpoint not found: {split_cand_gcnsa}")

    is_intra_scratch = False
    hgnn_ckpt_path = None

    if args.intra_encoder == 'hierarchical':
        if args.pretrained_hgnn:
            hgnn_ckpt_path = require_split_checkpoint(args.pretrained_hgnn)
        else:
            if args.hgnn_hidden == 256:
                hgnn_candidates = [
                    os.path.join(freez_chkp_dir, f"{args.dataset}_256_{args.split_seed}.pth"),
                    os.path.join(freez_chkp_dir, f"{args.dataset}_{args.split_seed}.pth"),
                    os.path.join(fhgnn_ckpt_dir, f"{args.dataset}_256_{args.split_seed}.pth"),
                    os.path.join(fhgnn_ckpt_dir, f"{args.dataset}_{args.split_seed}.pth"),
                ]
            else:
                hgnn_candidates = [
                    os.path.join(freez_chkp_dir, f"{args.dataset}_512_{args.split_seed}.pth"),
                    os.path.join(freez_chkp_dir, f"{args.dataset}_{args.split_seed}.pth"),
                    os.path.join(freez_chkp_dir, f"{args.dataset}_512_continued_{args.split_seed}.pth"),
                    os.path.join(fhgnn_ckpt_dir, f"{args.dataset}_512_{args.split_seed}.pth"),
                    os.path.join(fhgnn_ckpt_dir, f"{args.dataset}_{args.split_seed}.pth"),
                ]
            if args.split_seed == 88:
                if args.hgnn_hidden == 256:
                    hgnn_candidates.insert(0, os.path.join(freez_chkp_dir, f"{args.dataset}_256_88.pth"))
                else:
                    hgnn_candidates.insert(0, os.path.join(freez_chkp_dir, f"{args.dataset}_512_88.pth"))
            hgnn_ckpt_path = next((p for p in hgnn_candidates if os.path.exists(p)), None)
            if hgnn_ckpt_path is None:
                raise FileNotFoundError(f"Split-matched HGNN checkpoint not found for {args.dataset} split_seed={args.split_seed} in: {hgnn_candidates}")
    else:
        # For flat_dmpnn or hierarchical_dmpnn
        intra_ckpt_cand = args.pretrained_intra if args.pretrained_intra else args.pretrained_hgnn
        if intra_ckpt_cand:
            hgnn_ckpt_path = require_split_checkpoint(intra_ckpt_cand)
        elif not args.intra_scratch:
            discovered_cand = os.path.join(CURRENT_DIR, "checkpoints", f"{args.intra_encoder}_{args.dataset}_{args.hgnn_hidden}_{args.split_seed}.pth")
            if os.path.exists(discovered_cand):
                hgnn_ckpt_path = discovered_cand
            else:
                is_intra_scratch = True
                print(f"[INFO] No pretrained checkpoint found for {args.intra_encoder}. Training from scratch (Stage 1 will keep intra-encoder trainable).")
        else:
            is_intra_scratch = True
            print(f"[INFO] --intra_scratch specified. Training {args.intra_encoder} from scratch (Stage 1 will keep intra-encoder trainable).")

    print(f"\nLoading pretrained GCNSA from: {gcnsa_ckpt_path}")
    gcnsa_state = torch.load(gcnsa_ckpt_path, map_location=device)
    filtered_gcnsa = {k: v for k, v in gcnsa_state.items() if k in model.gcnsa.state_dict() and v.shape == model.gcnsa.state_dict()[k].shape}
    model.gcnsa.load_state_dict(filtered_gcnsa, strict=False)

    if hgnn_ckpt_path is not None:
        print(f"Loading pretrained intra-encoder from: {hgnn_ckpt_path}")
        hgnn_state = torch.load(hgnn_ckpt_path, map_location=device)
        filtered_hgnn = {k: v for k, v in hgnn_state.items() if k in model.hgnn.state_dict() and v.shape == model.hgnn.state_dict()[k].shape}
        model.hgnn.load_state_dict(filtered_hgnn, strict=False)
    else:
        print(f"Intra-encoder ({args.intra_encoder}) initialized from scratch.")

    # Initialize Criterion
    if task_type == 'classification':
        criterion = M.FocalLoss(alpha=1.0, gamma=2.0).to(device)
    else:
        if args.loss_fn == 'mse':
            criterion = MaskedMSELoss().to(device)
            print("Using Masked MSE Loss for regression")
        else:
            criterion = MaskedSmoothL1Loss().to(device)
            print("Using Masked Smooth L1 Loss for regression")

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total Parameters: {total_params:,}")

    # Save Config
    config = dict(vars(args))
    config['task_type'] = task_type
    config['primary_metric'] = primary_metric_name
    config['num_tasks'] = num_tasks
    config['total_parameters'] = total_params
    config['descriptor_dimension'] = prep_stats['descriptor_dim']
    config['inter_gsl_propagation_depth'] = args.inter_gsl_propagation_depth
    config['original_graph_propagation_depth'] = args.inter_gsl_propagation_depth if args.inter_gsl_propagation_depth is not None else (args.K - 1 if args.K > 1 else 0)
    config['learned_graph_propagation_depth'] = args.inter_gsl_propagation_depth if args.inter_gsl_propagation_depth is not None else 1
    config['intra_encoder'] = args.intra_encoder
    config['dmpnn_readout'] = args.dmpnn_readout
    config['is_intra_scratch'] = is_intra_scratch
    config['resolved_gcnsa_ckpt'] = os.path.abspath(gcnsa_ckpt_path) if gcnsa_ckpt_path else None
    config['resolved_hgnn_ckpt'] = os.path.abspath(hgnn_ckpt_path) if hgnn_ckpt_path else None
    config['resolved_intra_ckpt'] = os.path.abspath(hgnn_ckpt_path) if hgnn_ckpt_path else None
    config['resolved_desc_file'] = os.path.abspath(desc_file_path)
    if is_regression and y_train_mean is not None:
        config['train_target_mean'] = float(y_train_mean.item())
        config['train_target_std'] = float(y_train_std.item())
    with open(os.path.join(dataset_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    # Log the resolved settings without changing the original result files.
    run_log.update_config(**config)
    run_log.update_config(
        seed=args.train_seed, epsilon=0.9, r=3,
        fpn_data_file=os.path.abspath(desc_file_path),
        pretrained_gcnsa=os.path.abspath(gcnsa_ckpt_path) if gcnsa_ckpt_path else None,
        pretrained_hgnn=os.path.abspath(hgnn_ckpt_path) if hgnn_ckpt_path else None,
        output_dir=os.path.abspath(dataset_dir),
    )

    # Tracking History
    history = []
    start_train_time = time.time()
    sched_mode = 'min' if is_regression else 'max'

    # ==========================================================================
    # STAGE 1: Freeze Backbones (or Train Scratch Intra), Train Fusion Head + FPN
    # ==========================================================================
    intra_status_str = "Intra Trainable (Scratch)" if is_intra_scratch else "Graphs Frozen"
    fusion_label = "Gated-Bilinear Fusion" if args.fusion_type == 'original' else args.fusion_type.replace('_', ' ').title() + " Fusion"
    print("\n" + "=" * 50)
    print(f"🚀 STAGE 1: Training FPN and {fusion_label} ({intra_status_str})")
    print("=" * 50)

    model.freeze_backbones(freeze_intra=(not is_intra_scratch))
    stage1_params = [p for p in model.parameters() if p.requires_grad]
    optimizer1 = optim.AdamW(stage1_params, lr=args.lr_stage1, weight_decay=args.weight_decay)
    scheduler1 = optim.lr_scheduler.ReduceLROnPlateau(optimizer1, mode=sched_mode, factor=0.5, patience=15, min_lr=1e-5)

    stage1_best_val_score = float('inf') if is_regression else -1.0
    stage1_best_epoch = -1
    stage1_ckpt_path = os.path.join(dataset_dir, "stage1_best_checkpoint.pth")
    es_counter_s1 = 0

    # Precompute frozen GCNSA train embeddings for Stage 1
    with torch.no_grad():
        gcnsa_train_embs_s1, _ = model.gcnsa.forward_train(
            all_ecfp4_t[train_idx], train_adj_norm, K=args.K,
            inter_gsl_propagation_depth=args.inter_gsl_propagation_depth
        )
        gcnsa_train_embs_s1 = gcnsa_train_embs_s1.detach()

    for epoch in range(1, args.epochs_stage1 + 1):
        t0 = time.time()
        epoch_lr = optimizer1.param_groups[0]['lr']
        model.train()
        model.gcnsa.eval()
        if not is_intra_scratch:
            model.hgnn.eval()

        epoch_loss = 0.0
        epoch_valid_samples = 0

        for batch in train_loader:
            batch = batch.to(device)
            optimizer1.zero_grad()

            if is_intra_scratch:
                _, hgnn_embs = model.hgnn(batch, return_embeddings=True)
            else:
                with torch.no_grad():
                    _, hgnn_embs = model.hgnn(batch, return_embeddings=True)
                    hgnn_embs = hgnn_embs.detach()

            batch_train_pos = [train_id_to_pos[idx.item()] for idx in batch.id]
            batch_gcnsa_embs = gcnsa_train_embs_s1[batch_train_pos]
            batch_desc = all_desc_norm[batch.id]

            logits = model.fuse_and_predict(batch_gcnsa_embs, hgnn_embs, batch_desc)
            actual_bs = logits.shape[0]
            num_tasks = logits.shape[1]
            y = batch.y.view(actual_bs, num_tasks).to(torch.float32)

            if task_type == 'classification':
                is_valid = (y**2 > 0)
                target = (y + 1) / 2
            else:
                is_valid = ~torch.isnan(y)
                target = (y - y_train_mean) / (y_train_std + 1e-8) if y_train_std is not None else y

            loss = criterion(logits, target, is_valid)
            loss.backward()
            nn.utils.clip_grad_norm_(stage1_params, max_norm=1.0)
            optimizer1.step()

            n_valid = torch.sum(is_valid).item()
            epoch_loss += loss.item() * n_valid
            epoch_valid_samples += n_valid

        train_loss = epoch_loss / epoch_valid_samples if epoch_valid_samples > 0 else 0.0

        # Evaluate on Validation
        model.gcnsa.cache_train_state(
            all_ecfp4_t[train_idx], train_adj_norm, deg_fixed_train,
            K=args.K, inter_gsl_propagation_depth=args.inter_gsl_propagation_depth
        )
        val_loss, val_score, _, _, _ = evaluate_dataset(
            model, val_loader, all_ecfp4_t, all_desc_norm, device, criterion,
            K=args.K, inter_gsl_propagation_depth=args.inter_gsl_propagation_depth,
            task_type=task_type, y_mean=y_train_mean, y_std=y_train_std,
            compute_regression_secondary=False
        )
        model.gcnsa.invalidate_cache()

        scheduler1.step(val_score)
        cur_lr = optimizer1.param_groups[0]['lr']
        ep_time = time.time() - t0

        hist_entry = {
            "stage": 1,
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            f"val_{primary_metric_name}": val_score,
            "lr": cur_lr,
            "epoch_time_sec": ep_time
        }
        history.append(hist_entry)

        is_improvement = (val_score < stage1_best_val_score) if is_regression else (val_score > stage1_best_val_score)
        if is_improvement:
            stage1_best_val_score = val_score
            stage1_best_epoch = epoch
            torch.save(model.state_dict(), stage1_ckpt_path)
            es_counter_s1 = 0
        else:
            es_counter_s1 += 1

        # Report every epoch; LR is the rate actually used for its updates.
        print(f"S1-Epoch {epoch:03d} | LR: {epoch_lr:.2e} | Loss: {train_loss:.4f} | Val {primary_metric_name.upper()}: {val_score:.4f}")
        stopped = es_counter_s1 >= args.es_patience_s1

        if stopped:
            print(f"\n🛑 Early Stopping Triggered! No improvement in Val {primary_metric_name.upper()} for {args.es_patience_s1} epochs.")
            print("   ➤ Moving to Stage 2...")
            break

    print("\n   ➤ Loading the BEST weights from Stage 1 before Unfreezing...")
    model.load_state_dict(torch.load(stage1_ckpt_path, map_location=device))

    # ==========================================================================
    # STAGE 2: Unfreeze Backbones, End-to-End Fine-Tuning
    # ==========================================================================
    print("\n" + "=" * 50)
    print(f"🚀 STAGE 2: UNFREEZE ALL MODULES - Fine-Tuning with Small LR ({args.lr_stage2:g})")
    print("=" * 50)

    if hasattr(model, 'unfreeze_backbones'):
        model.unfreeze_backbones()
    else:
        for p in model.gcnsa.parameters():
            p.requires_grad = True
        for p in model.hgnn.parameters():
            p.requires_grad = True
        model.gcnsa.train()
        model.hgnn.train()
    stage2_params = [p for p in model.parameters() if p.requires_grad]
    optimizer2 = optim.AdamW(stage2_params, lr=args.lr_stage2, weight_decay=args.weight_decay)
    scheduler2 = optim.lr_scheduler.ReduceLROnPlateau(optimizer2, mode=sched_mode, factor=0.5, patience=8, min_lr=5e-7)

    stage2_best_val_score = float('inf') if is_regression else -1.0
    stage2_best_epoch = -1
    stage2_ckpt_path = os.path.join(dataset_dir, "stage2_best_checkpoint.pth")
    es_counter_s2 = 0

    if task_type == 'classification':
        total_train_valid_labels = int(sum((b.y.view(b.num_graphs, num_tasks)**2 > 0).sum().item() for b in train_loader))
    else:
        total_train_valid_labels = int(sum((~torch.isnan(b.y.view(b.num_graphs, num_tasks))).sum().item() for b in train_loader))

    for epoch in range(1, args.epochs_stage2 + 1):
        t0 = time.time()
        epoch_lr = optimizer2.param_groups[0]['lr']
        model.train()
        optimizer2.zero_grad()
        model.gcnsa.invalidate_cache()

        # 1. Full Train Graph Forward Pass
        gcnsa_train_embs, _ = model.gcnsa.forward_train(
            all_ecfp4_t[train_idx], train_adj_norm, K=args.K,
            inter_gsl_propagation_depth=args.inter_gsl_propagation_depth
        )
        gcnsa_embs_leaf = gcnsa_train_embs.detach().requires_grad_(True)

        epoch_loss = 0.0
        epoch_valid_samples = 0

        # 2. Mini-Batch Gradient Accumulation
        for batch in train_loader:
            batch = batch.to(device)

            _, hgnn_embs = model.hgnn(batch, return_embeddings=True)
            batch_train_pos = [train_id_to_pos[idx.item()] for idx in batch.id]
            batch_gcnsa_embs = gcnsa_embs_leaf[batch_train_pos]
            batch_desc = all_desc_norm[batch.id]

            logits = model.fuse_and_predict(batch_gcnsa_embs, hgnn_embs, batch_desc)
            actual_bs = logits.shape[0]
            num_tasks = logits.shape[1]
            y = batch.y.view(actual_bs, num_tasks).to(torch.float32)

            if task_type == 'classification':
                is_valid = (y**2 > 0)
                target = (y + 1) / 2
            else:
                is_valid = ~torch.isnan(y)
                target = (y - y_train_mean) / (y_train_std + 1e-8) if y_train_std is not None else y

            batch_loss = criterion(logits, target, is_valid)
            n_valid = torch.sum(is_valid).item()

            if n_valid > 0:
                loss_scaled = batch_loss * (n_valid / total_train_valid_labels)
                loss_scaled.backward()
                epoch_loss += batch_loss.item() * n_valid
                epoch_valid_samples += n_valid

        # 3. Backpropagate Accumulated Embedding Gradients into GCNSA
        if gcnsa_embs_leaf.grad is not None:
            gcnsa_train_embs.backward(gcnsa_embs_leaf.grad)

        # 4. Single Unified Optimizer Step
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer2.step()
        optimizer2.zero_grad()
        model.gcnsa.invalidate_cache()

        train_loss = epoch_loss / epoch_valid_samples if epoch_valid_samples > 0 else 0.0

        # Evaluate on Validation
        model.eval()
        model.gcnsa.cache_train_state(
            all_ecfp4_t[train_idx], train_adj_norm, deg_fixed_train,
            K=args.K, inter_gsl_propagation_depth=args.inter_gsl_propagation_depth
        )
        val_loss, val_score, _, _, _ = evaluate_dataset(
            model, val_loader, all_ecfp4_t, all_desc_norm, device, criterion,
            K=args.K, inter_gsl_propagation_depth=args.inter_gsl_propagation_depth,
            task_type=task_type, y_mean=y_train_mean, y_std=y_train_std,
            compute_regression_secondary=False
        )
        model.gcnsa.invalidate_cache()

        scheduler2.step(val_score)
        cur_lr = optimizer2.param_groups[0]['lr']
        ep_time = time.time() - t0

        hist_entry = {
            "stage": 2,
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            f"val_{primary_metric_name}": val_score,
            "lr": cur_lr,
            "epoch_time_sec": ep_time
        }
        history.append(hist_entry)

        is_improvement = (val_score < stage2_best_val_score) if is_regression else (val_score > stage2_best_val_score)
        if is_improvement:
            stage2_best_val_score = val_score
            stage2_best_epoch = epoch
            torch.save(model.state_dict(), stage2_ckpt_path)
            es_counter_s2 = 0
        else:
            es_counter_s2 += 1

        # Report every epoch; LR is the rate actually used for its updates.
        print(f"S2-Epoch {epoch:03d} | LR: {epoch_lr:.2e} | Loss: {train_loss:.4f} | Val {primary_metric_name.upper()}: {val_score:.4f}")
        stopped = es_counter_s2 >= args.es_patience_s2

        if stopped:
            print(f"\n🛑 Early Stopping Triggered! No improvement in Val {primary_metric_name.upper()} for {args.es_patience_s2} epochs.")
            print("   ➤ Ending Training...")
            break

    total_training_time_sec = time.time() - start_train_time

    # ==========================================================================
    # FINAL MODEL SELECTION (Validation-Only Policy)
    # ==========================================================================
    final_selected_ckpt_path = os.path.join(dataset_dir, "final_best_checkpoint.pth")
    if is_regression:
        stage2_is_better = (stage2_best_val_score <= stage1_best_val_score)
    else:
        stage2_is_better = (stage2_best_val_score >= stage1_best_val_score)

    if stage2_is_better:
        selected_stage = 2
        final_val_score = stage2_best_val_score
        source_ckpt = stage2_ckpt_path
    else:
        selected_stage = 1
        final_val_score = stage1_best_val_score
        source_ckpt = stage1_ckpt_path


    # Copy to final checkpoint
    final_state = torch.load(source_ckpt, map_location=device)
    torch.save(final_state, final_selected_ckpt_path)
    model.load_state_dict(final_state)

    ckpt_meta = {
        "dataset": args.dataset,
        "task_type": task_type,
        "train_seed": args.train_seed,
        "split_seed": args.split_seed,
        "K": args.K,
        "inter_gsl_propagation_depth": args.inter_gsl_propagation_depth,
        "original_graph_propagation_depth": args.inter_gsl_propagation_depth if args.inter_gsl_propagation_depth is not None else (args.K - 1 if args.K > 1 else 0),
        "learned_graph_propagation_depth": args.inter_gsl_propagation_depth if args.inter_gsl_propagation_depth is not None else 1,
        "intra_encoder": args.intra_encoder,
        "dmpnn_readout": args.dmpnn_readout,
        "is_intra_scratch": is_intra_scratch,
        "fusion_type": args.fusion_type,
        "fusion_param_matched": args.fusion_param_matched,
        "selected_stage": int(selected_stage),
        "final_val_score": float(final_val_score),
        "primary_metric": primary_metric_name,
        "source_checkpoint": os.path.basename(source_ckpt)
    }
    with open(os.path.join(dataset_dir, "checkpoint_metadata.json"), "w") as f:
        json.dump(ckpt_meta, f, indent=2)

    # ==========================================================================
    # HELD-OUT TEST EVALUATION (Evaluated Strictly ONCE on Final Selected Model)
    # ==========================================================================
    model.eval()
    model.gcnsa.cache_train_state(
        all_ecfp4_t[train_idx], train_adj_norm, deg_fixed_train,
        K=args.K, inter_gsl_propagation_depth=args.inter_gsl_propagation_depth
    )
    _, test_score, test_dict, y_true_test, y_scores_test = evaluate_dataset(
        model, test_loader, all_ecfp4_t, all_desc_norm, device, criterion,
        K=args.K, inter_gsl_propagation_depth=args.inter_gsl_propagation_depth,
        task_type=task_type, y_mean=y_train_mean, y_std=y_train_std,
        compute_loss=False
    )
    model.gcnsa.invalidate_cache()

    test_smiles = [smiles_list[idx] for idx in test_idx]

    if is_regression:
        test_rmse = test_dict['rmse']
        test_mae = test_dict['mae']
        test_r2 = test_dict['r2']


        preds_df = pd.DataFrame({
            "mol_id": test_idx,
            "smiles": test_smiles,
            "y_true": y_true_test.flatten(),
            "y_pred_real": y_scores_test.flatten(),
            "y_pred_norm": ((y_scores_test.flatten() - y_train_mean.item()) / (y_train_std.item() + 1e-8)) if y_train_std is not None else y_scores_test.flatten()
        })
        preds_csv_path = os.path.join(dataset_dir, "test_predictions.csv")
        preds_df.to_csv(preds_csv_path, index=False)

        # Metrics JSON for regression
        metrics = {
            "dataset": args.dataset.upper(),
            "task_type": "regression",
            "num_tasks": int(num_tasks),
            "split_seed": args.split_seed,
            "train_seed": args.train_seed,
            "K": args.K,
            "inter_gsl_propagation_depth": args.inter_gsl_propagation_depth,
            "original_graph_propagation_depth": args.inter_gsl_propagation_depth if args.inter_gsl_propagation_depth is not None else (args.K - 1 if args.K > 1 else 0),
            "learned_graph_propagation_depth": args.inter_gsl_propagation_depth if args.inter_gsl_propagation_depth is not None else 1,
            "intra_encoder": args.intra_encoder,
            "dmpnn_readout": args.dmpnn_readout,
            "is_intra_scratch": is_intra_scratch,
            "hgnn_depth": int(args.hgnn_depth),
            "hgnn_hidden": int(args.hgnn_hidden),
            "prep_mode": args.prep_mode,
            "fusion_mode": args.fusion_mode,
            "fusion_type": args.fusion_type,
            "fusion_param_matched": args.fusion_param_matched,
            "loss_fn": args.loss_fn,
            "train_target_mean": float(y_train_mean.item()) if y_train_mean is not None else None,
            "train_target_std": float(y_train_std.item()) if y_train_std is not None else None,
            "stage1_best_val_rmse": float(stage1_best_val_score),
            "stage1_best_epoch": int(stage1_best_epoch),
            "stage2_best_val_rmse": float(stage2_best_val_score),
            "stage2_best_epoch": int(stage2_best_epoch),
            "selected_stage": int(selected_stage),
            "final_val_rmse": float(final_val_score),
            "final_test_rmse": float(test_rmse),
            "final_test_mae": float(test_mae),
            "final_test_r2": float(test_r2),
            "total_parameters": int(total_params),
            "total_training_time_sec": float(total_training_time_sec)
        }
    else:
        # Classification metrics
        test_roc_auc = test_score
        valid_mask_flat = (y_true_test.flatten()**2 > 0)
        y_true_flat = ((y_true_test.flatten()[valid_mask_flat] + 1) / 2).astype(int)
        y_scores_flat = y_scores_test.flatten()[valid_mask_flat]
        y_probs_flat = 1.0 / (1.0 + np.exp(-y_scores_flat))
        y_preds_binary = (y_probs_flat >= 0.5).astype(int)

        test_pr_auc = float(average_precision_score(y_true_flat, y_probs_flat))
        test_f1 = float(f1_score(y_true_flat, y_preds_binary, zero_division=0))

        if num_tasks == 1:
            preds_df = pd.DataFrame({
                "mol_id": test_idx,
                "smiles": test_smiles,
                "y_true": y_true_flat,
                "y_pred_logit": y_scores_flat,
                "y_pred_prob": y_probs_flat,
                "y_pred_binary": y_preds_binary
            })
        else:
            pred_dict = {"mol_id": test_idx, "smiles": test_smiles}
            y_probs_mat = 1.0 / (1.0 + np.exp(-y_scores_test))
            for t in range(num_tasks):
                pred_dict[f"y_true_t{t}"] = ((y_true_test[:, t] + 1) / 2).astype(int)
                pred_dict[f"y_prob_t{t}"] = y_probs_mat[:, t]
            preds_df = pd.DataFrame(pred_dict)

        preds_csv_path = os.path.join(dataset_dir, "test_predictions.csv")
        preds_df.to_csv(preds_csv_path, index=False)

        metrics = {
            "dataset": args.dataset.upper(),
            "task_type": "classification",
            "num_tasks": int(num_tasks),
            "split_seed": args.split_seed,
            "train_seed": args.train_seed,
            "K": args.K,
            "inter_gsl_propagation_depth": args.inter_gsl_propagation_depth,
            "original_graph_propagation_depth": args.inter_gsl_propagation_depth if args.inter_gsl_propagation_depth is not None else (args.K - 1 if args.K > 1 else 0),
            "learned_graph_propagation_depth": args.inter_gsl_propagation_depth if args.inter_gsl_propagation_depth is not None else 1,
            "intra_encoder": args.intra_encoder,
            "dmpnn_readout": args.dmpnn_readout,
            "is_intra_scratch": is_intra_scratch,
            "hgnn_depth": int(args.hgnn_depth),
            "hgnn_hidden": int(args.hgnn_hidden),
            "prep_mode": args.prep_mode,
            "fusion_mode": args.fusion_mode,
            "fusion_type": args.fusion_type,
            "fusion_param_matched": args.fusion_param_matched,
            "loss_fn": args.loss_fn,
            "stage1_best_val_auc": float(stage1_best_val_score),
            "stage1_best_epoch": int(stage1_best_epoch),
            "stage2_best_val_auc": float(stage2_best_val_score),
            "stage2_best_epoch": int(stage2_best_epoch),
            "selected_stage": int(selected_stage),
            "final_val_auc": float(final_val_score),
            "final_test_auc": float(test_roc_auc),
            "final_test_pr_auc": float(test_pr_auc),
            "final_test_f1": float(test_f1),
            "total_parameters": int(total_params),
            "total_training_time_sec": float(total_training_time_sec)
        }

    # Selected validation epoch for the final training log.
    best_epoch = stage2_best_epoch if selected_stage == 2 else stage1_best_epoch

    # Save training_curves.csv
    curves_df = pd.DataFrame(history)
    curves_csv_path = os.path.join(dataset_dir, "training_curves.csv")
    curves_df.to_csv(curves_csv_path, index=False)

    # Save metrics.json
    metrics_path = os.path.join(dataset_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    # Save combined run_summary.json (Hyperparameters + Metrics)
    summary_record = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": args.dataset,
        "task_type": task_type,
        "primary_metric": primary_metric_name,
        "status": "COMPLETED",
        "output_dir": os.path.abspath(dataset_dir),
        "hyperparameters": config,
        "metrics": metrics
    }
    summary_path = os.path.join(dataset_dir, "run_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary_record, f, indent=2)

    # Append to master log: all_himgsl_runs.json
    master_log_path = os.path.join(CURRENT_DIR, "all_himgsl_runs.json")
    master_entries = []
    if os.path.exists(master_log_path):
        try:
            with open(master_log_path, "r") as f:
                master_entries = json.load(f)
        except Exception:
            master_entries = []
    master_entries.append(summary_record)
    with open(master_log_path, "w") as f:
        json.dump(master_entries, f, indent=2)

    # Match the reference log's final block; all values are from this run.
    metric_label = primary_metric_name.upper()
    print("\n" + "=" * 60)
    print("🎯 Optimization Finished!")
    print(f"✅ BEST MODEL (By Validation {metric_label} — Selected Stage: S{selected_stage}, Epoch {best_epoch:02d}):")
    print(f"   ➤ Stage 1 Best Val {metric_label} : {stage1_best_val_score:.4f} (Epoch {stage1_best_epoch:02d})")
    print(f"   ➤ Stage 2 Best Val {metric_label} : {stage2_best_val_score:.4f} (Epoch {stage2_best_epoch:02d})")
    print(f"   ➤ Final Validation {metric_label} : {final_val_score:.4f}")
    if is_regression:
        print(f"   ➤ Test RMSE            : {test_rmse:.4f}")
        print(f"   ➤ Test MAE             : {test_mae:.4f}")
        print(f"   ➤ Test R2              : {test_r2:.4f}")
    else:
        print(f"   ➤ Test AUC             : {test_roc_auc:.4f}")
        print(f"   ➤ Test PR-AUC          : {test_pr_auc:.4f}")
        print(f"   ➤ Test F1              : {test_f1:.4f}")
    print("=" * 60)


if __name__ == '__main__':
    main()
