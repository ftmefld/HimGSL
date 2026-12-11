import os
import sys
import argparse
import json
import tempfile
import traceback
from contextlib import redirect_stdout
import numpy as np
import random
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from torch_geometric.loader import DataLoader

import warnings
warnings.filterwarnings("ignore") 

def set_global_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed) 
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

SCRIPT_DIR = os.path.abspath(os.path.dirname(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

sys.path.append(os.path.join(os.path.dirname(__file__), 'inter-gsl/pygcn'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'intra-gnn'))

from models import GCNSA
from utils_data import load_data as load_gcnsa_data
from hgnn import HGNN
from splitters import scaffold_split
from loader import MoleculeDataset

def load_descriptors(file_path):
    """Read raw descriptor records by original molecule ID without float32 conversion."""
    rows = {}
    dimension = None
    with open(file_path, encoding='utf-8') as f:
        next(f, None)  # header
        for line_no, line in enumerate(f, start=2):
            if not line.strip():
                continue
            parts = line.rstrip('\r\n').split('\t')
            if len(parts) < 2:
                raise ValueError(f"Malformed descriptor row at {file_path}:{line_no}")
            mol_id = int(parts[0])
            if mol_id < 0 or mol_id in rows:
                raise ValueError(f"Invalid or duplicate descriptor ID {mol_id} at {file_path}:{line_no}")
            values = np.asarray(parts[1].split(','), dtype=np.float64)
            if dimension is None:
                dimension = values.size
            if values.size != dimension:
                raise ValueError(f"Inconsistent descriptor dimension for molecule {mol_id}")
            rows[mol_id] = values
    if not rows:
        raise ValueError(f"No descriptor records found in {file_path}")
    return rows


def prepare_repaired_descriptors(raw_rows, train_dataset, valid_dataset,
                                 test_dataset, mapping, total_nodes, device):
    """Fit on original train IDs, then align normalized rows to compact GCNSA indices."""
    # Reuse precisely the same implementation as inductive HimGSL V2.
    from preprocessing_repaired import fit_repaired_train_only_preprocessing

    split_ids = [[int(data.id.item()) for data in subset]
                 for subset in (train_dataset, valid_dataset, test_dataset)]
    if any(not ids for ids in split_ids) or len(split_ids[0]) < 2:
        raise ValueError("Repaired preprocessing requires nonempty splits and at least two training molecules.")
    all_split_ids = [mol_id for ids in split_ids for mol_id in ids]
    if len(set(all_split_ids)) != len(all_split_ids):
        raise ValueError("Duplicate molecule IDs within or across scaffold splits.")
    missing = sorted(set(all_split_ids) - raw_rows.keys())
    if missing:
        raise ValueError(f"Missing descriptor rows for {len(missing)} split molecules; first IDs: {missing[:10]}")

    # Build an ID-aware matrix, not a GCNSA-sized matrix indexed by original IDs.
    row_ids = sorted(raw_rows)
    id_to_row = {mol_id: row for row, mol_id in enumerate(row_ids)}
    raw_matrix = np.stack([raw_rows[mol_id] for mol_id in row_ids])
    if raw_matrix.shape[1] < 43:
        raise ValueError("The supplied repaired preprocessing module assumes at least 43 descriptor columns for its Ipc audit.")
    train_idx, val_idx, test_idx = [[id_to_row[mol_id] for mol_id in ids]
                                    for ids in split_ids]
    normalized, prep_stats = fit_repaired_train_only_preprocessing(
        raw_matrix, train_idx, val_idx, test_idx
    )
    if normalized.shape != raw_matrix.shape or normalized.dtype != torch.float32:
        raise ValueError("Unexpected output shape or dtype from repaired preprocessing.")
    if not torch.isfinite(normalized).all():
        raise FloatingPointError("Repaired preprocessing returned non-finite descriptors.")

    # Preserve the original zero-descriptor fallback for molecules without a
    # GCNSA mapping, while ensuring mapped molecules use their own descriptors.
    compact_mapping = mapping.detach().cpu().numpy()
    src_rows, dst_rows = [], []
    for mol_id in all_split_ids:
        if mol_id < 0 or mol_id >= len(compact_mapping):
            raise ValueError(f"Molecule ID {mol_id} is outside the GCNSA mapping.")
        compact_id = int(compact_mapping[mol_id])
        if compact_id < 0:
            continue
        if compact_id >= total_nodes:
            raise ValueError(f"GCNSA index {compact_id} for molecule {mol_id} is out of bounds.")
        src_rows.append(id_to_row[mol_id])
        dst_rows.append(compact_id)
    if len(set(dst_rows)) != len(dst_rows):
        raise ValueError("Multiple molecule IDs map to the same GCNSA row.")
    compact = torch.zeros((total_nodes, raw_matrix.shape[1]), dtype=torch.float32)
    if dst_rows:
        compact[dst_rows] = normalized[src_rows]
    return compact.to(device), prep_stats


class MaskedSmoothL1Loss(nn.Module):
    def __init__(self):
        super(MaskedSmoothL1Loss, self).__init__()

    def forward(self, inputs, targets, valid_mask):
        loss = F.smooth_l1_loss(inputs, targets, reduction='none')
        loss = torch.where(valid_mask, loss, torch.zeros_like(loss))
        return torch.sum(loss) / (torch.sum(valid_mask) + 1e-8)

class DES(nn.Module):
    def __init__(self, fp_dim=1024, hidden_dim_des=64, dropout_des=0.5):
        super(DES, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(fp_dim, 256), nn.BatchNorm1d(256), nn.SiLU(), 
            nn.Dropout(dropout_des), nn.Linear(256, hidden_dim_des),
            nn.BatchNorm1d(hidden_dim_des), nn.SiLU()
        )
    def forward(self, x): 
        return self.net(x)

class GatedBilinearTransformerFusion(nn.Module):
    def __init__(self, gcnsa_model, hgnn_model, des_model, 
                 gcnsa_dim, hgnn_dim, des_dim, out_dim, hidden_dim=64, dropout_rate=0.5):
        super(GatedBilinearTransformerFusion, self).__init__()
        
        self.gcnsa = gcnsa_model
        self.gcnsa.fc1 = nn.Identity()
        self.gcnsa.layers = nn.ModuleList([]) 
        self.hgnn = hgnn_model
        self.des = des_model
        
        self.proj_g = nn.Linear(gcnsa_dim, hidden_dim)
        self.proj_h = nn.Linear(hgnn_dim, hidden_dim)
        self.proj_f = nn.Linear(des_dim, hidden_dim)
        
        self.bn_g = nn.BatchNorm1d(hidden_dim)
        self.bn_h = nn.BatchNorm1d(hidden_dim)
        self.bn_f = nn.BatchNorm1d(hidden_dim)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout_rate)
        
        self.bilinear = nn.Bilinear(hidden_dim, hidden_dim, hidden_dim * 2)
        self.gate = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim * 2), nn.Sigmoid())
        
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 3, 128), nn.BatchNorm1d(128), nn.SiLU(),
            nn.Dropout(dropout_rate), nn.Linear(128, out_dim)
        )

    def fuse_and_predict(self, emb_g, emb_h, emb_f):
        proj_emb_g = self.proj_g(emb_g)
        proj_emb_h = self.proj_h(emb_h)
        proj_emb_f = self.proj_f(self.des(emb_f))
        
        x1 = self.dropout(self.act(self.bn_h(proj_emb_h)))
        x2 = self.dropout(self.act(self.bn_g(proj_emb_g)))
        x3 = self.dropout(self.act(self.bn_f(proj_emb_f)))
        
        bilinear_interaction = self.bilinear(proj_emb_h, proj_emb_g)
        gated_x12 = torch.cat([x1, x2], dim=1) * self.gate(bilinear_interaction) 
        
        return self.classifier(torch.cat([gated_x12, x3], dim=1))

def train_epoch(model, device, train_loader, optimizer, criterion, gcnsa_features, gcnsa_adj, des_features, K, mapping, y_mean, y_std, is_stage2=False):
    model.train()
    total_loss = 0.0
    valid_samples = 0
    
    if not is_stage2:
        model.gcnsa.eval()
        model.hgnn.eval()
        with torch.no_grad():
            gcnsa_embs_full, _ = model.gcnsa(gcnsa_features, gcnsa_adj, K)
            gcnsa_embs_full = gcnsa_embs_full.detach()
    else:
        model.gcnsa.train()
        model.hgnn.train()
        gcnsa_embs_full, _ = model.gcnsa(gcnsa_features, gcnsa_adj, K)
        gcnsa_embs_leaf = gcnsa_embs_full.detach().requires_grad_(True)
    
    for batch in tqdm(train_loader, desc="Training Batches", leave=False):
        batch = batch.to(device)
        optimizer.zero_grad()
        
        if not is_stage2:
            with torch.no_grad(): 
                _, hgnn_embs = model.hgnn(batch, return_embeddings=True)
            hgnn_embs = hgnn_embs.detach()
        else:
            _, hgnn_embs = model.hgnn(batch, return_embeddings=True)
        
        safe_batch_id = torch.clamp(batch.id, min=0, max=mapping.size(0) - 1)
        batch_gcnsa_idx = mapping[safe_batch_id]
        valid_mask = (batch_gcnsa_idx >= 0) & (batch_gcnsa_idx < gcnsa_embs_full.size(0)) & (batch.id >= 0) & (batch.id < mapping.size(0))
        
        if not is_stage2:
            batch_gcnsa_embs = torch.zeros((batch.id.size(0), gcnsa_embs_full.size(1)), device=device, dtype=gcnsa_embs_full.dtype)
            if valid_mask.any(): 
                batch_gcnsa_embs[valid_mask] = gcnsa_embs_full[batch_gcnsa_idx[valid_mask]]
        else:
            batch_gcnsa_embs = torch.zeros((batch.id.size(0), gcnsa_embs_leaf.size(1)), device=device, dtype=gcnsa_embs_leaf.dtype)
            if valid_mask.any(): 
                batch_gcnsa_embs[valid_mask] = gcnsa_embs_leaf[batch_gcnsa_idx[valid_mask]]
                
        batch_fp_features = torch.zeros((batch.id.size(0), des_features.size(1)), device=device, dtype=des_features.dtype)
        if valid_mask.any(): 
            batch_fp_features[valid_mask] = des_features[batch_gcnsa_idx[valid_mask]]
        
        logits = model.fuse_and_predict(batch_gcnsa_embs, hgnn_embs, batch_fp_features)
        
        y = batch.y.view(logits.shape[0], logits.shape[1]).to(torch.float32) 
        is_valid = ~torch.isnan(y)
        
        y_norm = (y - y_mean) / (y_std + 1e-8)
        
        loss = criterion(logits, y_norm, is_valid) 
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        total_loss += loss.item() * torch.sum(is_valid).item()
        valid_samples += torch.sum(is_valid).item()
        
        optimizer.step()

    if is_stage2 and gcnsa_embs_leaf.grad is not None:
        gcnsa_embs_full.backward(gcnsa_embs_leaf.grad)
        optimizer.step()
        
    return total_loss / valid_samples if valid_samples > 0 else 0

@torch.no_grad()
def eval_epoch(model, device, loader, criterion, gcnsa_features, gcnsa_adj, des_features, K, mapping, y_mean, y_std, return_predictions=False):
    model.eval()
    gcnsa_embs_full, _ = model.gcnsa(gcnsa_features, gcnsa_adj, K)
    
    y_true = []
    y_scores = []
    total_loss = 0.0
    valid_samples = 0
    
    for batch in loader:
        batch = batch.to(device)
        _, hgnn_embs = model.hgnn(batch, return_embeddings=True)
        
        safe_batch_id = torch.clamp(batch.id, min=0, max=mapping.size(0) - 1)
        batch_gcnsa_idx = mapping[safe_batch_id]
        valid_mask = (batch_gcnsa_idx >= 0) & (batch_gcnsa_idx < gcnsa_embs_full.size(0)) & (batch.id >= 0) & (batch.id < mapping.size(0))
        
        batch_gcnsa_embs = torch.zeros((batch.id.size(0), gcnsa_embs_full.size(1)), device=device, dtype=gcnsa_embs_full.dtype)
        batch_fp_features = torch.zeros((batch.id.size(0), des_features.size(1)), device=device, dtype=des_features.dtype)
        
        if valid_mask.any():
            batch_gcnsa_embs[valid_mask] = gcnsa_embs_full[batch_gcnsa_idx[valid_mask]]
            batch_fp_features[valid_mask] = des_features[batch_gcnsa_idx[valid_mask]]
        
        logits = model.fuse_and_predict(batch_gcnsa_embs, hgnn_embs, batch_fp_features)
        y = batch.y.view(logits.shape[0], logits.shape[1]).to(torch.float32)
        
        is_valid = ~torch.isnan(y)
        
        y_norm = (y - y_mean) / (y_std + 1e-8)
        loss = criterion(logits, y_norm, is_valid)
        total_loss += loss.item() * torch.sum(is_valid).item()
        valid_samples += torch.sum(is_valid).item()
        
        logits_real = (logits * y_std) + y_mean
        
        valid_idx = is_valid.cpu().numpy()
        y_true.extend(y.cpu().numpy()[valid_idx])
        y_scores.extend(logits_real.cpu().numpy()[valid_idx])

    y_true = np.array(y_true)
    y_scores = np.array(y_scores)

    if len(y_true) > 0:
        rmse = np.sqrt(mean_squared_error(y_true, y_scores))
        mae = mean_absolute_error(y_true, y_scores)
    else:
        rmse, mae = float("nan"), float("nan")
        
    avg_loss = total_loss / valid_samples if valid_samples > 0 else 0.0
    
    if return_predictions:
        return avg_loss, rmse, mae, y_true, y_scores
    return avg_loss, rmse, mae

class _Tee:
    """Keep stdout live in the terminal and save a UTF-8 text log."""
    def __init__(self, terminal, log):
        self.terminal = terminal
        self.log = log

    def write(self, text):
        self.log.write(text)
        self.log.flush()
        try:
            self.terminal.write(text)
        except UnicodeEncodeError:
            encoding = self.terminal.encoding or 'utf-8'
            self.terminal.write(text.encode(encoding, errors='replace').decode(encoding))
        self.terminal.flush()
        return len(text)

    def flush(self):
        self.log.flush()
        self.terminal.flush()

    def __getattr__(self, name):
        return getattr(self.terminal, name)


def _write_json(path, record):
    # Atomic replacement keeps the latest complete JSON readable during training.
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(record, f, indent=2, allow_nan=False)
        f.write('\n')
    os.replace(tmp, path)


def _fmt(value, digits=4):
    return f'{value:.{digits}f}' if value is not None else 'N/A'


def main():
    parser = argparse.ArgumentParser(description='Gated Bilinear Fusion for REGRESSION')
    parser.add_argument('--dataset', type=str, default='esol')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--K', type=int, default=1)
    parser.add_argument('--gcnsa_hd', type=int, default=64)
    parser.add_argument('--epsilon', type=float, default=0.85)
    parser.add_argument('--r', type=int, default=3)
    parser.add_argument('--hgnn_depth', type=int, default=3)
    parser.add_argument('--hgnn_hidden', type=int, default=512)
    parser.add_argument('--des_data_file', '--fpn_data_file', dest='des_data_file', type=str, default='esol_3d_rdkit_features.txt')
    parser.add_argument('--epochs_stage1', type=int, default=120) 
    parser.add_argument('--epochs_stage2', type=int, default=40)
    parser.add_argument('--lr_stage1', type=float, default=3e-4) 
    parser.add_argument('--lr_stage2', type=float, default=1e-5)
    parser.add_argument('--weight_decay', type=float, default=5e-2)
    parser.add_argument('--pretrained_gcnsa', type=str, default='')
    parser.add_argument('--pretrained_hgnn', type=str, default='')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--split_seed', type=int, default=42)
    parser.add_argument('--es_patience_s1', type=int, default=20)
    parser.add_argument('--es_patience_s2', type=int, default=15)

    parser.add_argument('--log_dir', type=str, default=os.path.join('training_logs', 'transductive'))
    args = parser.parse_args()

    root_dir = os.getcwd()
    log_root = os.path.abspath(args.log_dir)
    os.makedirs(log_root, exist_ok=True)
    run_dir = tempfile.mkdtemp(prefix=f"{args.dataset}_S{args.seed}_SP{args.split_seed}_", dir=log_root)
    save_path = os.path.join(root_dir, f"{args.dataset}_GatedBilinear_Reg_S{args.seed}_SP{args.split_seed}.pth")
    config_path = os.path.join(run_dir, 'config.json')
    config = {
        'dataset': args.dataset, 'batch_size': args.batch_size, 'K': args.K,
        'gcnsa_hd': args.gcnsa_hd, 'epsilon': args.epsilon, 'r': args.r,
        'hgnn_depth': args.hgnn_depth, 'hgnn_hidden': args.hgnn_hidden,
        'fpn_data_file': os.path.join(root_dir, 'inter-gsl', 'new_data', args.dataset, os.path.basename(args.des_data_file)),
        'epochs_stage1': args.epochs_stage1, 'epochs_stage2': args.epochs_stage2,
        'lr_stage1': args.lr_stage1, 'lr_stage2': args.lr_stage2,
        'weight_decay': args.weight_decay,
        'pretrained_gcnsa': args.pretrained_gcnsa, 'pretrained_hgnn': args.pretrained_hgnn,
        'seed': args.seed, 'split_seed': args.split_seed,
        'es_patience_s1': args.es_patience_s1, 'es_patience_s2': args.es_patience_s2,
        'log_dir': args.log_dir, 'working_directory': root_dir,
    }
    config['prep_mode'] = 'repaired'
    _write_json(config_path, config)

    try:
        with open(os.path.join(run_dir, 'training.log'), 'w', encoding='utf-8', buffering=1) as log:
            with redirect_stdout(_Tee(sys.stdout, log)):
                print(f"Training logs: {run_dir}")
                try:
                    _run_training(args, root_dir, save_path, config, config_path)
                    print(f"Logs saved to: {run_dir}")
                except BaseException:
                    print(traceback.format_exc(), end='')
                    raise
    finally:
        os.chdir(root_dir)


def _run_training(args, root_dir, save_path, config, config_path):
    if args.epochs_stage1 < 1 or args.epochs_stage2 < 0:
        raise ValueError('Stage 1 needs at least one epoch; Stage 2 cannot be negative.')
    set_global_seed(args.seed)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | Task: REGRESSION | Dataset: {args.dataset} | Seed: {args.seed} | Split Seed: {args.split_seed}")

    if args.dataset in ["esol", "freesolv", "lipophilicity"]: 
        num_tasks = 1
    else: 
        num_tasks = 1
        
    print("\n[1] Loading GCNSA Inter-Molecular Graph...")
    os.chdir(os.path.join(root_dir, 'inter-gsl', 'pygcn'))
    gcnsa_adj, gcnsa_features, _ = load_gcnsa_data(args.dataset, num_labels=num_tasks)
    gcnsa_adj, gcnsa_features = gcnsa_adj.to(device), gcnsa_features.to(device)
    total_gcnsa_nodes = gcnsa_features.shape[0]
    
    print("\n[1.5] Loading Secondary Fingerprints...")
    raw_file_name = os.path.basename(args.des_data_file)
    des_file_path = os.path.join(root_dir, 'inter-gsl/new_data', args.dataset, raw_file_name)
    try:
        raw_descriptor_rows = load_descriptors(des_file_path)
    except FileNotFoundError:
        alt_path = os.path.join(root_dir, 'intra-gnn/dataset', raw_file_name)
        try:
            des_file_path = alt_path
            raw_descriptor_rows = load_descriptors(alt_path)
        except FileNotFoundError:
            des_file_path = os.path.abspath(args.des_data_file)
            raw_descriptor_rows = load_descriptors(args.des_data_file)
        
    config['fpn_data_file'] = os.path.abspath(des_file_path)
    _write_json(config_path, config)
    
    edge_path = os.path.join(root_dir, 'inter-gsl/new_data', args.dataset, 'ecfp_graph_edges.txt')
    valid_ids_set = set()
    with open(edge_path) as f:
        f.readline()
        for line in f:
            src, dst = map(int, line.rstrip().split('\t'))
            valid_ids_set.add(src); valid_ids_set.add(dst)
    valid_gcnsa_ids = torch.tensor(sorted(list(valid_ids_set)), dtype=torch.long, device=device)
    
    os.chdir(os.path.join(root_dir, 'intra-gnn'))
    print("\n[2] Loading HGNN Molecular Hierarchical Graphs...")
    hgnn_data_path = os.path.join('.', 'dataset', args.dataset)
    hgnn_dataset = MoleculeDataset(hgnn_data_path, dataset=args.dataset)
    
    smiles_list = [hgnn_dataset.data.smi[i] for i in range(len(hgnn_dataset))]
    max_hgnn_id = len(hgnn_dataset)
    max_valid_id = valid_gcnsa_ids.max().item() + 1 if len(valid_gcnsa_ids) > 0 else 0
    max_id = max(max_hgnn_id, max_valid_id)
    mapping = torch.full((max_id,), -1, dtype=torch.long, device=device)
    safe_valid_ids = valid_gcnsa_ids[torch.arange(len(valid_gcnsa_ids)) < total_gcnsa_nodes]
    mapping[safe_valid_ids] = torch.arange(len(safe_valid_ids), device=device)
    
    train_dataset, valid_dataset, test_dataset = scaffold_split(
        hgnn_dataset, smiles_list, null_value=0, frac_train=0.8, frac_valid=0.1, frac_test=0.1, seed=args.split_seed
    )

    # Use the same repaired train-only preprocessing as inductive HimGSL V2.
    print("   ➤ Normalizing RDKit 2D+3D Features (Repaired, Train Only)...")
    des_features, prep_stats = prepare_repaired_descriptors(
        raw_descriptor_rows, train_dataset, valid_dataset, test_dataset,
        mapping, total_gcnsa_nodes, device
    )
    fingerprint_dim = des_features.shape[1]
    config['prep_mode'] = 'repaired'
    config['descriptor_preprocessing_version'] = prep_stats['pipeline_version']
    config['descriptor_dimension'] = int(fingerprint_dim)
    config['descriptor_preprocessing_stats'] = prep_stats
    _write_json(config_path, config)

    print("\n[2.5] Calculating Target (Y) Normalization Statistics...")
    train_y_list = []
    for data in train_dataset:
        if data.y is not None:
            train_y_list.extend(data.y.view(-1).tolist())
    train_y_arr = np.array(train_y_list)
    train_y_arr = train_y_arr[~np.isnan(train_y_arr)] 
    
    y_mean = torch.tensor(np.mean(train_y_arr), dtype=torch.float32, device=device)
    y_std = torch.tensor(np.std(train_y_arr), dtype=torch.float32, device=device)
    if y_std.item() == 0: y_std = torch.tensor(1.0, dtype=torch.float32, device=device)
    print(f"   ➤ Y-Mean: {y_mean.item():.4f} | Y-Std: {y_std.item():.4f}")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader   = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader  = DataLoader(test_dataset,  batch_size=args.batch_size, shuffle=False)

    print("\n[3] Initializing Models...")
    
    base_gcnsa = GCNSA(nfeat=gcnsa_features.shape[1], nhid=args.gcnsa_hd, nclass=num_tasks, dropout1=0.3, epsilon=args.epsilon, n_samples=gcnsa_adj.size(0), r=args.r).to(device)
    base_hgnn = HGNN(data_name=args.dataset, atom_fdim=89, bond_fdim=98, hidden_size=args.hgnn_hidden, depth=args.hgnn_depth, device=device, out_dim=num_tasks).to(device)
    
    def safe_load_weights(model, path, model_name):
        print(f"   ➤ Loading weights for {model_name}...")
        pretrained_dict = torch.load(path, map_location=device)
        model_dict = model.state_dict()
        filtered_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict and v.shape == model_dict[k].shape}
        model_dict.update(filtered_dict)
        model.load_state_dict(model_dict)

    config['pretrained_gcnsa'] = os.path.abspath(args.pretrained_gcnsa) if args.pretrained_gcnsa else ''
    config['pretrained_hgnn'] = os.path.abspath(args.pretrained_hgnn) if args.pretrained_hgnn else ''
    _write_json(config_path, config)
    if args.pretrained_gcnsa and os.path.exists(args.pretrained_gcnsa): 
        safe_load_weights(base_gcnsa, args.pretrained_gcnsa, "GCNSA")
    if args.pretrained_hgnn and os.path.exists(args.pretrained_hgnn): 
        safe_load_weights(base_hgnn, args.pretrained_hgnn, "HGNN")

    base_des = DES(fp_dim=fingerprint_dim, hidden_dim_des=64, dropout_des=0.5).to(device)

    fusion_model = GatedBilinearTransformerFusion(
        gcnsa_model=base_gcnsa, hgnn_model=base_hgnn, des_model=base_des,
        gcnsa_dim=args.gcnsa_hd * 2, hgnn_dim=args.hgnn_hidden, des_dim=64,
        out_dim=num_tasks, hidden_dim=64, dropout_rate=0.5 
    ).to(device)

    criterion = MaskedSmoothL1Loss().to(device) 
    
    
    print("\n" + "="*50)
    print("🚀 STAGE 1: Training FPN and Gated-Bilinear Fusion (Graphs Frozen)")
    print("="*50)
    
    for param in fusion_model.gcnsa.parameters(): param.requires_grad = False
    for param in fusion_model.hgnn.parameters(): param.requires_grad = False

    stage1_params = [p for p in fusion_model.parameters() if p.requires_grad]
    optimizer1 = optim.AdamW(stage1_params, lr=args.lr_stage1, weight_decay=args.weight_decay)
    scheduler1 = optim.lr_scheduler.ReduceLROnPlateau(optimizer1, mode='min', factor=0.5, patience=15, min_lr=1e-5)

    best_val_rmse = float('inf')
    selected_stage = None
    best_val_epoch = None
    best_s1_val_rmse = None
    best_s1_val_epoch = None
    best_s2_val_rmse = None
    best_s2_val_epoch = None
    es_counter_s1 = 0 

    for epoch in range(1, args.epochs_stage1 + 1):
        train_loss = train_epoch(fusion_model, device, train_loader, optimizer1, criterion, gcnsa_features, gcnsa_adj, des_features, args.K, mapping, y_mean, y_std, is_stage2=False)
        val_loss, val_rmse, val_mae = eval_epoch(fusion_model, device, val_loader, criterion, gcnsa_features, gcnsa_adj, des_features, args.K, mapping, y_mean, y_std)
        
        scheduler1.step(val_rmse)
        
        if np.isfinite(val_rmse) and val_rmse < best_val_rmse:
            best_val_rmse = float(val_rmse)
            torch.save(fusion_model.state_dict(), save_path)
            selected_stage = 'S1'
            best_val_epoch = epoch
            best_s1_val_rmse = best_val_rmse
            best_s1_val_epoch = epoch
            es_counter_s1 = 0
        else:
            es_counter_s1 += 1 
            
        current_lr = optimizer1.param_groups[0]['lr']
        print(f"S1-Epoch {epoch:03d} | LR: {current_lr:.2e} | Loss: {train_loss:.4f} | Val RMSE: {val_rmse:.4f}")

        if es_counter_s1 >= args.es_patience_s1:
            print(f"\n🛑 Early Stopping! No improvement in Val RMSE for {args.es_patience_s1} epochs.")
            break

    if best_s1_val_epoch is None:
        raise RuntimeError('Stage 1 did not produce a finite validation RMSE; no checkpoint selected.')
    print(f"\n   ➤ Loading the BEST weights from Stage 1 before Unfreezing...")
    fusion_model.load_state_dict(torch.load(save_path, map_location=device))

    print("\n" + "="*50)
    print(f"🚀 STAGE 2: UNFREEZE ALL MODULES - Fine-Tuning with Small LR ({args.lr_stage2})")
    print("="*50)
    
    for param in fusion_model.gcnsa.parameters(): param.requires_grad = True
    for param in fusion_model.hgnn.parameters(): param.requires_grad = True
    
    stage2_params = [p for p in fusion_model.parameters() if p.requires_grad]
    optimizer2 = optim.AdamW(stage2_params, lr=args.lr_stage2, weight_decay=args.weight_decay)
    scheduler2 = optim.lr_scheduler.ReduceLROnPlateau(optimizer2, mode='min', factor=0.5, patience=8, min_lr=5e-7)

    es_counter_s2 = 0

    for epoch in range(1, args.epochs_stage2 + 1):
        train_loss = train_epoch(fusion_model, device, train_loader, optimizer2, criterion, gcnsa_features, gcnsa_adj, des_features, args.K, mapping, y_mean, y_std, is_stage2=True)
        val_loss, val_rmse, val_mae = eval_epoch(fusion_model, device, val_loader, criterion, gcnsa_features, gcnsa_adj, des_features, args.K, mapping, y_mean, y_std)
        
        scheduler2.step(val_rmse)
        
        # Record the best Stage 2 validation score separately, while preserving
        # the original early-stopping rule against the global best validation RMSE.
        if np.isfinite(val_rmse) and (best_s2_val_rmse is None or val_rmse < best_s2_val_rmse):
            best_s2_val_rmse = float(val_rmse)
            best_s2_val_epoch = epoch
        if np.isfinite(val_rmse) and val_rmse < best_val_rmse:
            best_val_rmse = float(val_rmse)
            torch.save(fusion_model.state_dict(), save_path)
            selected_stage = 'S2'
            best_val_epoch = epoch
            es_counter_s2 = 0
        else:
            es_counter_s2 += 1 
            
        current_lr = optimizer2.param_groups[0]['lr']
        print(f"S2-Epoch {epoch:03d} | LR: {current_lr:.2e} | Loss: {train_loss:.4f} | Val RMSE: {val_rmse:.4f}")

        if es_counter_s2 >= args.es_patience_s2:
            print(f"\n🛑 Early Stopping! No improvement in Val RMSE for {args.es_patience_s2} epochs.")
            break

    # Evaluate test labels only once, after validation-only model selection.
    fusion_model.load_state_dict(torch.load(save_path, map_location=device))
    _, test_rmse, test_mae, y_true_test, y_scores_test = eval_epoch(
        fusion_model, device, test_loader, criterion, gcnsa_features, gcnsa_adj,
        des_features, args.K, mapping, y_mean, y_std, return_predictions=True)
    test_r2 = float(r2_score(y_true_test, y_scores_test)) if len(y_true_test) >= 2 else None
    test_rmse = float(test_rmse) if np.isfinite(test_rmse) else None
    test_mae = float(test_mae) if np.isfinite(test_mae) else None
    test_r2 = test_r2 if test_r2 is not None and np.isfinite(test_r2) else None

    print("\n" + "="*60)
    print("🎯 Optimization Finished!")
    print(f"✅ BEST MODEL (By Validation RMSE — Selected Stage: {selected_stage}, Epoch {best_val_epoch:02d}):")
    print(f"   ➤ Stage 1 Best Val RMSE : {best_s1_val_rmse:.4f} (Epoch {best_s1_val_epoch:02d})")
    s2_epoch = f"{best_s2_val_epoch:02d}" if best_s2_val_epoch is not None else 'N/A'
    print(f"   ➤ Stage 2 Best Val RMSE : {_fmt(best_s2_val_rmse)} (Epoch {s2_epoch})")
    print(f"   ➤ Final Validation RMSE : {best_val_rmse:.4f}")
    print(f"   ➤ Test RMSE             : {_fmt(test_rmse)}")
    print(f"   ➤ Test MAE              : {_fmt(test_mae)}")
    print(f"   ➤ Test R2               : {_fmt(test_r2)}")
    print("="*60)

if __name__ == "__main__":
    main()
