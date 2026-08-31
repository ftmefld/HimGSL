import os
import sys
import argparse
import numpy as np
import random
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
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

sys.path.append(os.path.join(os.path.dirname(__file__), 'inter-gsl/pygcn'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'intra-gnn'))

from models import GCNSA
from utils_data import load_data as load_gcnsa_data
from hgnn import HGNN
from splitters import scaffold_split
from loader import MoleculeDataset

def load_descriptors(file_path, total_nodes):
    node_feats = {}
    with open(file_path) as f:
        f.readline()
        for line in f:
            parts = line.rstrip().split('\t')
            idx = int(parts[0])
            feat = np.array(parts[1].split(','), dtype=np.float32)
            node_feats[idx] = feat
            
    fp_len = len(next(iter(node_feats.values())))
    features_matrix = np.zeros((total_nodes, fp_len), dtype=np.float32)
    
    for idx, feat in node_feats.items():
        if idx < total_nodes:
            features_matrix[idx] = feat
            
    return torch.tensor(features_matrix)

class FocalLoss(nn.Module):
    def __init__(self, alpha=1.0, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets, valid_mask):
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        focal_loss = torch.where(valid_mask, focal_loss, torch.zeros_like(focal_loss))
        return torch.sum(focal_loss) / (torch.sum(valid_mask) + 1e-8)

class DES(nn.Module):
    def __init__(self, fp_dim=1024, hidden_dim_des=64, dropout_des=0.5):
        super(DES, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(fp_dim, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(), 
            nn.Dropout(dropout_des), 
            nn.Linear(256, hidden_dim_des),
            nn.BatchNorm1d(hidden_dim_des),
            nn.SiLU()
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
        
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.Sigmoid()
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 3, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, out_dim)
        )

    def fuse_and_predict(self, emb_g, emb_h, emb_f):
        proj_emb_g = self.proj_g(emb_g)
        proj_emb_h = self.proj_h(emb_h)
        
        des_features = self.des(emb_f)
        proj_emb_f = self.proj_f(des_features)
        
        x1 = self.dropout(self.act(self.bn_h(proj_emb_h)))
        x2 = self.dropout(self.act(self.bn_g(proj_emb_g)))
        x3 = self.dropout(self.act(self.bn_f(proj_emb_f)))
        
        bilinear_interaction = self.bilinear(proj_emb_h, proj_emb_g)
        
        x12_concat = torch.cat([x1, x2], dim=1)
        
        gate_value = self.gate(bilinear_interaction)
        gated_x12 = x12_concat * gate_value 
        
        z_combined = torch.cat([gated_x12, x3], dim=1) 
        
        logits = self.classifier(z_combined) 
        
        return logits

def train_epoch(model, device, train_loader, optimizer, criterion, gcnsa_features, gcnsa_adj, des_features, K, mapping, is_stage2=False):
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
        
        batch_gcnsa_idx = mapping[batch.id]
        
        if not is_stage2:
            batch_gcnsa_embs = torch.zeros((batch.id.size(0), gcnsa_embs_full.size(1)), device=device, dtype=gcnsa_embs_full.dtype)
            valid_mask = batch_gcnsa_idx >= 0
            if valid_mask.any():
                batch_gcnsa_embs[valid_mask] = gcnsa_embs_full[batch_gcnsa_idx[valid_mask]]
        else:
            batch_gcnsa_embs = torch.zeros((batch.id.size(0), gcnsa_embs_leaf.size(1)), device=device, dtype=gcnsa_embs_leaf.dtype)
            valid_mask = batch_gcnsa_idx >= 0
            if valid_mask.any():
                batch_gcnsa_embs[valid_mask] = gcnsa_embs_leaf[batch_gcnsa_idx[valid_mask]]
                
        batch_fp_features = torch.zeros((batch.id.size(0), des_features.size(1)), device=device, dtype=des_features.dtype)
        if valid_mask.any():
            batch_fp_features[valid_mask] = des_features[batch_gcnsa_idx[valid_mask]]
        
        logits = model.fuse_and_predict(batch_gcnsa_embs, hgnn_embs, batch_fp_features)
        
        actual_batch_size = logits.shape[0]
        num_tasks_current = logits.shape[1]
        
        y = batch.y.view(actual_batch_size, num_tasks_current).to(torch.float32) 
        
        is_valid = y**2 > 0
        target = (y + 1) / 2
        
        loss = criterion(logits, target, is_valid)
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
def eval_epoch(model, device, loader, criterion, gcnsa_features, gcnsa_adj, des_features, K, mapping):
    model.eval()
    gcnsa_embs_full, _ = model.gcnsa(gcnsa_features, gcnsa_adj, K)
    
    y_true = []
    y_scores = []
    total_loss = 0.0
    valid_samples = 0
    
    for batch in loader:
        batch = batch.to(device)
        _, hgnn_embs = model.hgnn(batch, return_embeddings=True)
        
        batch_gcnsa_idx = mapping[batch.id]
        batch_gcnsa_embs = torch.zeros((batch.id.size(0), gcnsa_embs_full.size(1)), device=device, dtype=gcnsa_embs_full.dtype)
        batch_fp_features = torch.zeros((batch.id.size(0), des_features.size(1)), device=device, dtype=des_features.dtype)
        
        valid_mask = batch_gcnsa_idx >= 0
        if valid_mask.any():
            batch_gcnsa_embs[valid_mask] = gcnsa_embs_full[batch_gcnsa_idx[valid_mask]]
            batch_fp_features[valid_mask] = des_features[batch_gcnsa_idx[valid_mask]]
        
        logits = model.fuse_and_predict(batch_gcnsa_embs, hgnn_embs, batch_fp_features)
        
        actual_batch_size = logits.shape[0]
        num_tasks_current = logits.shape[1]
        
        y = batch.y.view(actual_batch_size, num_tasks_current).to(torch.float32)
        
        is_valid = y**2 > 0
        target = (y + 1) / 2
        
        loss = criterion(logits, target, is_valid)
        total_loss += loss.item() * torch.sum(is_valid).item()
        valid_samples += torch.sum(is_valid).item()
        
        y_true.append(y)
        y_scores.append(logits)

    y_true = torch.cat(y_true, dim=0).cpu().numpy()
    y_scores = torch.cat(y_scores, dim=0).cpu().numpy()

    roc_list = []
    for i in range(y_true.shape[1]):
        if np.sum(y_true[:, i] == 1) > 0 and np.sum(y_true[:, i] == -1) > 0:
            is_valid_i = y_true[:, i]**2 > 0
            roc_list.append(roc_auc_score((y_true[is_valid_i, i] + 1) / 2, y_scores[is_valid_i, i]))
            
    eval_roc = sum(roc_list) / len(roc_list) if len(roc_list) > 0 else float("nan")
    avg_loss = total_loss / valid_samples if valid_samples > 0 else 0.0
    
    return avg_loss, eval_roc

def main():
    parser = argparse.ArgumentParser(description='Gated Bilinear Fusion (with Early Stopping)')
    parser.add_argument('--dataset', type=str, default='clintox')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--K', type=int, default=1)
    parser.add_argument('--gcnsa_hd', type=int, default=64)
    parser.add_argument('--epsilon', type=float, default=0.9)
    parser.add_argument('--r', type=int, default=3)
    parser.add_argument('--hgnn_depth', type=int, default=3)
    parser.add_argument('--hgnn_hidden', type=int, default=512)
    parser.add_argument('--des_data_file', type=str, default='clintox_3d_rdkit_features.txt')
    
    parser.add_argument('--epochs_stage1', type=int, default=120) 
    parser.add_argument('--epochs_stage2', type=int, default=40)
    parser.add_argument('--lr_stage1', type=float, default=5e-4) 
    parser.add_argument('--lr_stage2', type=float, default=5e-5)
    
    parser.add_argument('--weight_decay', type=float, default=5e-2)
    
    parser.add_argument('--pretrained_gcnsa', type=str, default='')
    parser.add_argument('--pretrained_hgnn', type=str, default='')

    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--split_seed', type=int, default=42)
    
    parser.add_argument('--es_patience_s1', type=int, default=20, help='Early stopping patience for Stage 1')
    parser.add_argument('--es_patience_s2', type=int, default=15, help='Early stopping patience for Stage 2')

    args = parser.parse_args()
    
    set_global_seed(args.seed)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | Task: CLASSIFICATION | Dataset: {args.dataset}")

    if args.dataset == "tox21": num_tasks = 12
    elif args.dataset == "toxcast": num_tasks = 617
    elif args.dataset == "sider": num_tasks = 27
    elif args.dataset == "clintox": num_tasks = 2
    else: num_tasks = 1
        
    root_dir = os.getcwd()
    
    print("\n Loading Inter-Molecular Relation Graph...")
    os.chdir(os.path.join(root_dir, 'inter-gsl', 'pygcn'))
    gcnsa_adj, gcnsa_features, _ = load_gcnsa_data(args.dataset, num_labels=num_tasks)
    gcnsa_adj, gcnsa_features = gcnsa_adj.to(device), gcnsa_features.to(device)
    total_gcnsa_nodes = gcnsa_features.shape[0]
    
    print(f"\n Loading 2D+3D Descriptors...")
    des_file_path = os.path.join(root_dir, 'inter-gsl/new_data', args.dataset, args.des_data_file)
    try:
        des_features = load_descriptors(des_file_path, total_nodes=total_gcnsa_nodes).to(device)
    except FileNotFoundError:
        des_features = load_descriptors(args.des_data_file, total_nodes=total_gcnsa_nodes).to(device)
        
    descriptor_dim = des_features.shape[1]

    des_mean = des_features.mean(dim=0, keepdim=True)
    des_std = des_features.std(dim=0, keepdim=True)
    des_features = (des_features - des_mean) / (des_std + 1e-8)
    des_features = torch.nan_to_num(des_features, nan=0.0, posinf=0.0, neginf=0.0)
    
    edge_path = os.path.join(root_dir, 'inter-gsl/new_data', args.dataset, 'ecfp_graph_edges.txt')
    valid_ids_set = set()
    with open(edge_path) as f:
        f.readline()
        for line in f:
            src, dst = map(int, line.rstrip().split('\t'))
            valid_ids_set.add(src)
            valid_ids_set.add(dst)
    valid_gcnsa_ids = torch.tensor(sorted(list(valid_ids_set)), dtype=torch.long, device=device)
    
    os.chdir(os.path.join(root_dir, 'intra-gnn'))
    print("\n Loading Hierarchical Molecular Graphs...")
    hgnn_data_path = os.path.join('.', 'dataset', args.dataset)
    hgnn_dataset = MoleculeDataset(hgnn_data_path, dataset=args.dataset)
    
    smiles_list = [hgnn_dataset.data.smi[i] for i in range(len(hgnn_dataset))]
    mapping = torch.full((len(hgnn_dataset),), -1, dtype=torch.long, device=device)
    mapping[valid_gcnsa_ids] = torch.arange(len(valid_gcnsa_ids), device=device)
    
    train_dataset, valid_dataset, test_dataset = scaffold_split(
        hgnn_dataset, smiles_list, null_value=0, frac_train=0.8, frac_valid=0.1, frac_test=0.1, seed=args.split_seed
    )

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader   = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader  = DataLoader(test_dataset,  batch_size=args.batch_size, shuffle=False)

    print("\n Initializing Models...")
    
    base_gcnsa = GCNSA(
        nfeat=gcnsa_features.shape[1], nhid=args.gcnsa_hd,
        nclass=num_tasks, dropout1=0.3, epsilon=args.epsilon, 
        n_samples=gcnsa_adj.size(0), r=args.r
    ).to(device)
    
    base_hgnn = HGNN(
        data_name=args.dataset, atom_fdim=89, bond_fdim=98,
        hidden_size=args.hgnn_hidden, depth=args.hgnn_depth, 
        device=device, out_dim=num_tasks
    ).to(device)
    
    def safe_load_weights(model, path, model_name):
        print(f"   ➤ Loading weights for {model_name}...")
        pretrained_dict = torch.load(path, map_location=device)
        model_dict = model.state_dict()
        filtered_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict and v.shape == model_dict[k].shape}
        model_dict.update(filtered_dict)
        model.load_state_dict(model_dict)

    if args.pretrained_gcnsa and os.path.exists(args.pretrained_gcnsa):
        safe_load_weights(base_gcnsa, args.pretrained_gcnsa, "GCNSA")
    if args.pretrained_hgnn and os.path.exists(args.pretrained_hgnn):
        safe_load_weights(base_hgnn, args.pretrained_hgnn, "HGNN")

    base_des = DES(fp_dim=descriptor_dim, hidden_dim_des=64, dropout_des=0.5).to(device)

    fusion_model = GatedBilinearTransformerFusion(
        gcnsa_model=base_gcnsa, hgnn_model=base_hgnn, des_model=base_des,
        gcnsa_dim=args.gcnsa_hd * 2, hgnn_dim=args.hgnn_hidden, des_dim=64,
        out_dim=num_tasks, hidden_dim=64, dropout_rate=0.5 
    ).to(device)

    criterion = FocalLoss(alpha=1.0, gamma=2.0).to(device)
    
    save_path = os.path.join(root_dir, f"{args.dataset}_GatedBilinear_S{args.seed}_SP{args.split_seed}.pth")
    
    absolute_best_test_auc = -1.0
    absolute_best_test_epoch = -1
    
    print("\n" + "="*50)
    print("🚀 STAGE 1: (Graphs Frozen)")
    print("="*50)
    
    for param in fusion_model.gcnsa.parameters(): param.requires_grad = False
    for param in fusion_model.hgnn.parameters(): param.requires_grad = False

    stage1_params = [p for p in fusion_model.parameters() if p.requires_grad]
    optimizer1 = optim.AdamW(stage1_params, lr=args.lr_stage1, weight_decay=args.weight_decay)
    scheduler1 = optim.lr_scheduler.ReduceLROnPlateau(optimizer1, mode='max', factor=0.5, patience=15, min_lr=1e-5)

    best_val_auc = -1.0
    test_auc_at_best_val = -1.0
    es_counter_s1 = 0 

    for epoch in range(1, args.epochs_stage1 + 1):
        train_loss = train_epoch(fusion_model, device, train_loader, optimizer1, criterion, gcnsa_features, gcnsa_adj, des_features, args.K, mapping, is_stage2=False)
        val_loss, val_auc = eval_epoch(fusion_model, device, val_loader, criterion, gcnsa_features, gcnsa_adj, des_features, args.K, mapping)
        test_loss, test_auc = eval_epoch(fusion_model, device, test_loader, criterion, gcnsa_features, gcnsa_adj, des_features, args.K, mapping)
        
        scheduler1.step(val_auc)
        
        if test_auc > absolute_best_test_auc:
            absolute_best_test_auc, absolute_best_test_epoch = test_auc, f"Stage1_Epoch_{epoch}"
            
        if val_auc > best_val_auc:
            best_val_auc, test_auc_at_best_val = val_auc, test_auc
            torch.save(fusion_model.state_dict(), save_path)
            es_counter_s1 = 0 
        else:
            es_counter_s1 += 1 
            
        current_lr = optimizer1.param_groups[0]['lr']
        print(f"S1-Epoch {epoch:03d} | LR: {current_lr:.2e} | Loss: {train_loss:.4f} | Val AUC: {val_auc:.4f} | Test AUC: {test_auc:.4f}")

        if es_counter_s1 >= args.es_patience_s1:
            print(f"\n🛑 Early Stopping Triggered! No improvement in Val AUC for {args.es_patience_s1} epochs.")
            print(f"   ➤ Moving to Stage 2...\n")
            break

    print(f"\n   ➤ Loading the BEST weights from Stage 1 before Unfreezing...")
    fusion_model.load_state_dict(torch.load(save_path))

    print("\n" + "="*50)
    print(f"🚀 STAGE 2: UNFREEZE ALL MODULES - Fine-Tuning ({args.lr_stage2})")
    print("="*50)
    
    for param in fusion_model.gcnsa.parameters(): param.requires_grad = True
    for param in fusion_model.hgnn.parameters(): param.requires_grad = True
    
    stage2_params = [p for p in fusion_model.parameters() if p.requires_grad]
    optimizer2 = optim.AdamW(stage2_params, lr=args.lr_stage2, weight_decay=args.weight_decay)
    scheduler2 = optim.lr_scheduler.ReduceLROnPlateau(optimizer2, mode='max', factor=0.5, patience=8, min_lr=5e-7)

    es_counter_s2 = 0

    for epoch in range(1, args.epochs_stage2 + 1):
        train_loss = train_epoch(fusion_model, device, train_loader, optimizer2, criterion, gcnsa_features, gcnsa_adj, des_features, args.K, mapping, is_stage2=True)
        val_loss, val_auc = eval_epoch(fusion_model, device, val_loader, criterion, gcnsa_features, gcnsa_adj, des_features, args.K, mapping)
        test_loss, test_auc = eval_epoch(fusion_model, device, test_loader, criterion, gcnsa_features, gcnsa_adj, des_features, args.K, mapping)
        
        scheduler2.step(val_auc)
        
        if test_auc > absolute_best_test_auc:
            absolute_best_test_auc, absolute_best_test_epoch = test_auc, f"Stage2_Epoch_{epoch}"
            
        if val_auc > best_val_auc:
            best_val_auc, test_auc_at_best_val = val_auc, test_auc
            torch.save(fusion_model.state_dict(), save_path)
            es_counter_s2 = 0 
        else:
            es_counter_s2 += 1 
            
        current_lr = optimizer2.param_groups[0]['lr']
        print(f"S2-Epoch {epoch:03d} | LR: {current_lr:.2e} | Loss: {train_loss:.4f} | Val: {val_auc:.4f} | Test: {test_auc:.4f}")

        if es_counter_s2 >= args.es_patience_s2:
            print(f"\n🛑 Early Stopping Triggered! No improvement in Val AUC for {args.es_patience_s2} epochs.")
            print(f"   ➤ Ending Training...\n")
            break

    print("\n" + "="*60)
    print("🎯 Optimization Finished!")
    print(f"✅ BEST MODEL (By Validation AUC):")
    print(f"   ➤ Validation AUC : {best_val_auc:.4f}")
    print(f"   ➤ Test AUC       : {test_auc_at_best_val:.4f}")
    print("-" * 60)
    print(f"🚀 ABSOLUTE BEST TEST AUC:")
    print(f"   ➤ Test AUC       : {absolute_best_test_auc:.4f} (Observed at: {absolute_best_test_epoch})")
    print("="*60)

if __name__ == "__main__":
    main()