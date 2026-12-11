import argparse
import csv
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from data_utils import load_dataset_inductive_v2, DATASET_CONFIGS
from inductive_models_v2 import InductiveGCNSAV2


def compute_metrics(
    logits_or_preds: torch.Tensor,
    labels: torch.Tensor,
    task_type: str,
    y_mean: torch.Tensor = None,
    y_std: torch.Tensor = None,
    threshold: float = 0.5
) -> dict:
    """Computes classification (ROC-AUC, Acc, Prec, Rec, F1) or regression (RMSE, MAE, R2) metrics."""
    if task_type == 'classification':
        probs = torch.sigmoid(logits_or_preds).detach().cpu().numpy()
        y_true = labels.detach().cpu().numpy().astype(int)

        if y_true.ndim == 1:
            y_true = y_true.reshape(-1, 1)
            probs = probs.reshape(-1, 1)

        n_tasks = y_true.shape[1]
        auc_list = []
        for t in range(n_tasks):
            y_t = y_true[:, t]
            p_t = probs[:, t]
            if len(np.unique(y_t)) > 1:
                auc_list.append(roc_auc_score(y_t, p_t))

        mean_auc = float(np.mean(auc_list)) if auc_list else 0.5
        preds = (probs >= threshold).astype(int)

        acc = float(accuracy_score(y_true.ravel(), preds.ravel()))
        prec = float(precision_score(y_true.ravel(), preds.ravel(), zero_division=0))
        rec = float(recall_score(y_true.ravel(), preds.ravel(), zero_division=0))
        f1 = float(f1_score(y_true.ravel(), preds.ravel(), zero_division=0))

        return {
            'auc': mean_auc,
            'acc': acc,
            'precision': prec,
            'recall': rec,
            'f1': f1,
            'valid_tasks': len(auc_list)
        }
    elif task_type == 'regression':
        preds_norm = logits_or_preds.detach().cpu().numpy()
        y_true = labels.detach().cpu().numpy()
        if y_mean is not None and y_std is not None:
            mean_np = y_mean.detach().cpu().numpy()
            std_np = y_std.detach().cpu().numpy()
            preds_orig = preds_norm * std_np + mean_np
        else:
            preds_orig = preds_norm

        rmse = float(np.sqrt(mean_squared_error(y_true, preds_orig)))
        mae = float(mean_absolute_error(y_true, preds_orig))
        r2 = float(r2_score(y_true, preds_orig))
        return {
            'rmse': rmse,
            'mae': mae,
            'r2': r2
        }
    else:
        raise ValueError(f"Unknown task_type: {task_type}")


def train_run(
    dataset_name: str,
    K: int,
    seed: int = 42,
    split_seed: int = 88,
    epochs: int = 200,
    lr: float = 1e-3,
    wd: float = 1e-4,
    nhid: int = 512,
    dropout: float = 0.5,
    epsilon: float = 0.9,
    r: int = 3,
    patience: int = 40,
    output_dir: str = None,
    device_str: str = 'cuda'
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device('cuda' if device_str == 'cuda' and torch.cuda.is_available() else 'cpu')
    d_lower = dataset_name.lower()
    run_name = f"{d_lower}_k{K}"

    if output_dir is None:
        if split_seed != 88:
            output_dir = os.path.join('experiments', 'inductive_gcnsa_v2', f"{run_name}_split{split_seed}")
        else:
            output_dir = os.path.join('experiments', 'inductive_gcnsa_v2', run_name)
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n============================================================")
    print(f"Inductive GCNSA V2 Training: {dataset_name.upper()} | K={K} ({'Dual-Topology' if K==2 else 'Single-Topology Control'})")
    print(f"Device: {device} | Train Seed: {seed} | Split Seed: {split_seed}")
    print(f"Similarity: Jaccard/Tanimoto > 0.3 | Hidden Dim: {nhid}")
    print(f"Output Directory: {output_dir}")
    print(f"============================================================")

    data = load_dataset_inductive_v2(d_lower, split_seed=split_seed, output_dir=output_dir, device=device)
    task_type = data['task_type']
    X_train = data['X_train']
    y_train_raw = data['y_train']
    y_train_target = data['y_train_target']
    adj_train = data['adj_train']
    deg_train = data['deg_train_self']
    X_val = data['X_val']
    y_val_raw = data['y_val']
    y_val_target = data['y_val_target']
    X_test = data['X_test']
    y_test_raw = data['y_test']
    y_test_target = data['y_test_target']
    y_mean = data['y_mean']
    y_std = data['y_std']
    num_tasks = data['num_tasks']

    print(f"Loaded {dataset_name.upper()} ({task_type}): Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}, Tasks={num_tasks}")
    print(f"Fixed Jaccard Graph: Edges={data['graph_stats']['edges_with_self_loops']}, Density={data['graph_stats']['density_with_self_loops']:.4f}")

    model = InductiveGCNSAV2(
        nfeat=X_train.size(1),
        nhid=nhid,
        nclass=num_tasks,
        dropout1=dropout,
        epsilon=epsilon,
        r=r,
        K=K
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    if task_type == 'classification':
        criterion = nn.BCEWithLogitsLoss()
        mode = 'max'
        metric_name = 'auc'
        best_val_score = float('-inf')
    else:
        criterion = nn.MSELoss()
        mode = 'min'
        metric_name = 'rmse'
        best_val_score = float('inf')

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode=mode, factor=0.5, patience=15, min_lr=1e-5)

    best_ckpt_path = os.path.join(output_dir, f'inductive_gcnsa_{d_lower}_best_{split_seed}.pth')
    curves_csv_path = os.path.join(output_dir, 'training_curves.csv')
    metrics_json_path = os.path.join(output_dir, 'metrics.json')
    config_json_path = os.path.join(output_dir, 'config.json')

    config = {
        'dataset': dataset_name.upper(),
        'task_type': task_type,
        'primary_metric': metric_name,
        'K': K,
        'topology_mode': 'Dual-Topology (Fixed Jaccard + Learned GSL)' if K == 2 else 'Single-Topology Control (Learned GSL only)',
        'fixed_graph_active': (K >= 2),
        'similarity_metric': 'Jaccard / Tanimoto',
        'similarity_threshold': 0.3,
        'threshold_rule': 'J(i, j) > 0.3',
        'train_seed': seed,
        'split_seed': split_seed,
        'n_train': len(X_train),
        'n_val': len(X_val),
        'n_test': len(X_test),
        'nfeat': X_train.size(1),
        'nhid': nhid,
        'nclass': num_tasks,
        'lr': lr,
        'weight_decay': wd,
        'dropout': dropout,
        'epsilon': epsilon,
        'r': r,
        'max_epochs': epochs,
        'patience': patience,
        'device': str(device)
    }
    if task_type == 'regression':
        config['train_target_mean'] = float(y_mean.view(-1)[0].item())
        config['train_target_std'] = float(y_std.view(-1)[0].item())
    with open(config_json_path, 'w') as f:
        json.dump(config, f, indent=2)

    csv_file = open(curves_csv_path, 'w', newline='')
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(['epoch', 'train_loss', f'train_{metric_name}', 'val_loss', f'val_{metric_name}', 'lr'])

    best_epoch = 0
    patience_counter = 0
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        # 1. Train on training graph only
        model.train()
        optimizer.zero_grad()

        train_out, _ = model(X_train, adj_train, K=K)
        loss_train = criterion(train_out, y_train_target)
        loss_train.backward()
        optimizer.step()

        train_metrics = compute_metrics(train_out, y_train_raw, task_type, y_mean=y_mean, y_std=y_std)
        train_score = train_metrics[metric_name]
        train_loss_val = loss_train.item()

        # 2. Inductive Validation (Query-to-Train)
        model.eval()
        with torch.no_grad():
            model.cache_train_state(X_train, adj_train, deg_fixed_train=deg_train, K=K)
            val_out, _ = model.forward_inductive(X_val, K=K)
            loss_val = criterion(val_out, y_val_target)
            val_metrics = compute_metrics(val_out, y_val_raw, task_type, y_mean=y_mean, y_std=y_std)

        val_score = val_metrics[metric_name]
        val_loss_val = loss_val.item()

        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_score)

        csv_writer.writerow([epoch, f"{train_loss_val:.6f}", f"{train_score:.6f}", f"{val_loss_val:.6f}", f"{val_score:.6f}", f"{current_lr:.6e}"])
        csv_file.flush()

        is_better = (val_score > best_val_score) if mode == 'max' else (val_score < best_val_score)
        if is_better:
            best_val_score = val_score
            best_epoch = epoch
            patience_counter = 0
            torch.save(model.state_dict(), best_ckpt_path)
            saved_indicator = " [*BEST SAVED*]"
        else:
            patience_counter += 1
            saved_indicator = ""

        if epoch % 5 == 0 or epoch == 1 or is_better:
            print(f"Epoch {epoch:03d} | Train Loss: {train_loss_val:.4f} {metric_name.upper()}: {train_score:.4f} | Val Loss: {val_loss_val:.4f} {metric_name.upper()}: {val_score:.4f} (Best: {best_val_score:.4f} @ Ep {best_epoch}){saved_indicator}")

        if patience_counter >= patience:
            print(f"[Early Stopping] No improvement for {patience} epochs.")
            break

    total_training_time = time.time() - start_time
    csv_file.close()
    print(f"Optimization finished in {total_training_time:.2f}s.")

    # 3. Final Evaluation on Best Validation Checkpoint
    # Frozen protocol: Load the saved best-validation model
    best_model = InductiveGCNSAV2(
        nfeat=X_train.size(1),
        nhid=nhid,
        nclass=num_tasks,
        dropout1=dropout,
        epsilon=epsilon,
        r=r,
        K=K
    ).to(device)
    best_model.load_state_dict(torch.load(best_ckpt_path, map_location=device))
    best_model.eval()

    with torch.no_grad():
        best_model.cache_train_state(X_train, adj_train, deg_fixed_train=deg_train, K=K)

        final_train_out, _ = best_model(X_train, adj_train, K=K)
        final_train_loss = criterion(final_train_out, y_train_target).item()
        final_train_metrics = compute_metrics(final_train_out, y_train_raw, task_type, y_mean=y_mean, y_std=y_std)

        final_val_out, _ = best_model.forward_inductive(X_val, K=K)
        final_val_loss = criterion(final_val_out, y_val_target).item()
        final_val_metrics = compute_metrics(final_val_out, y_val_raw, task_type, y_mean=y_mean, y_std=y_std)

        # Held-out Test evaluation strictly once
        final_test_out, _ = best_model.forward_inductive(X_test, K=K)
        final_test_loss = criterion(final_test_out, y_test_target).item()
        final_test_metrics = compute_metrics(final_test_out, y_test_raw, task_type, y_mean=y_mean, y_std=y_std)

    print(f"\n============================================================")
    print(f"Final Evaluation on {dataset_name.upper()} (K={K}, {task_type}):")
    print(f"  Best Epoch: {best_epoch}")
    print(f"  Train: Loss = {final_train_loss:.4f} | {metric_name.upper()} = {final_train_metrics[metric_name]:.4f}")
    print(f"  Val  : Loss = {final_val_loss:.4f} | {metric_name.upper()} = {final_val_metrics[metric_name]:.4f}")
    if task_type == 'classification':
        print(f"  Test : Loss = {final_test_loss:.4f} | AUC = {final_test_metrics['auc']:.4f} (Acc: {final_test_metrics['acc']*100:.2f}%, F1: {final_test_metrics['f1']:.4f})")
    else:
        print(f"  Test : Loss = {final_test_loss:.4f} | RMSE = {final_test_metrics['rmse']:.4f} (MAE: {final_test_metrics['mae']:.4f}, R2: {final_test_metrics['r2']:.4f})")
    print(f"============================================================")

    metrics_record = {
        'dataset': dataset_name.upper(),
        'task_type': task_type,
        'primary_metric': metric_name,
        'K': K,
        'topology_mode': 'Dual-Topology (Fixed Jaccard + Learned GSL)' if K == 2 else 'Single-Topology Control (Learned GSL only)',
        'fixed_graph_active': (K >= 2),
        'similarity_metric': 'Jaccard / Tanimoto',
        'similarity_threshold': 0.3,
        'threshold_rule': 'J(i, j) > 0.3',
        'train_seed': seed,
        'split_seed': split_seed,
        'nhid': nhid,
        'dropout': dropout,
        'epsilon': epsilon,
        'r': r,
        'best_epoch': best_epoch,
        'total_epochs_trained': epoch,
        'training_time_seconds': total_training_time,
        'train': {
            'loss': final_train_loss,
            **final_train_metrics
        },
        'val': {
            'loss': final_val_loss,
            **final_val_metrics
        },
        'test': {
            'loss': final_test_loss,
            **final_test_metrics
        }
    }

    with open(metrics_json_path, 'w') as f:
        json.dump(metrics_record, f, indent=2)

    return metrics_record


def main():
    parser = argparse.ArgumentParser(description="Inductive GCNSA V2 Controlled Experiments")
    parser.add_argument('--dataset', type=str, default='bace', choices=list(DATASET_CONFIGS.keys()))
    parser.add_argument('--K', type=int, default=2, choices=[1, 2])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--split_seed', type=int, default=88)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--nhid', type=int, default=512, help="Hidden dimension (default: 512)")
    parser.add_argument('--lr', type=float, default=1e-3, help="Learning rate (default: 1e-3)")
    parser.add_argument('--wd', type=float, default=1e-4, help="Weight decay (default: 1e-4)")
    parser.add_argument('--dropout', type=float, default=0.5, help="Dropout rate (default: 0.5)")
    parser.add_argument('--epsilon', type=float, default=0.9, help="GSL cosine threshold epsilon (default: 0.9)")
    parser.add_argument('--r', type=int, default=3, help="GSL top-r neighbors per node (default: 3)")
    parser.add_argument('--patience', type=int, default=40)
    parser.add_argument('--output_dir', type=str, default=None, help="Output directory")
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    train_run(
        dataset_name=args.dataset,
        K=args.K,
        seed=args.seed,
        split_seed=args.split_seed,
        epochs=args.epochs,
        patience=args.patience,
        lr=args.lr,
        wd=args.wd,
        nhid=args.nhid,
        dropout=args.dropout,
        epsilon=args.epsilon,
        r=args.r,
        output_dir=args.output_dir,
        device_str=args.device
    )


if __name__ == '__main__':
    main()
