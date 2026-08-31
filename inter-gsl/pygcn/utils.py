import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score

def _to_numpy(x: torch.Tensor):
    return x.detach().cpu().numpy()

def _as_1d(a):
    return a.squeeze(axis=1) if (a.ndim == 2 and a.shape[1] == 1) else a

def _sigmoid_np(x):
    return 1.0 / (1.0 + np.exp(-x))

def _maybe_probs(x_np: np.ndarray):
    x_min, x_max = np.min(x_np), np.max(x_np)
    if x_min < 0.0 or x_max > 1.0:
        return _sigmoid_np(x_np)
    return x_np

def precision(output: torch.Tensor, labels: torch.Tensor, threshold: float = 0.5):
    y_true = _to_numpy(labels)
    y_pred_src = _to_numpy(output)

    if y_pred_src.ndim == 2 and y_pred_src.shape[1] > 1 and y_true.ndim == 1:
        preds = np.argmax(y_pred_src, axis=1)
        return precision_score(y_true, preds, average='macro', zero_division=0)

    probs = _maybe_probs(y_pred_src)
    preds = (probs >= threshold).astype(int)

    if y_true.ndim == 1 and preds.ndim == 2 and preds.shape[1] == 1:
        preds = _as_1d(preds)

    avg = 'macro' if y_true.ndim == 2 else 'binary'
    return precision_score(y_true, preds, average=avg, zero_division=0)

def recall(output: torch.Tensor, labels: torch.Tensor, threshold: float = 0.5):
    y_true = _to_numpy(labels)
    y_pred_src = _to_numpy(output)

    if y_pred_src.ndim == 2 and y_pred_src.shape[1] > 1 and y_true.ndim == 1:
        preds = np.argmax(y_pred_src, axis=1)
        return recall_score(y_true, preds, average='macro', zero_division=0)

    probs = _maybe_probs(y_pred_src)
    preds = (probs >= threshold).astype(int)
    
    if y_true.ndim == 1 and preds.ndim == 2 and preds.shape[1] == 1:
        preds = _as_1d(preds)

    avg = 'macro' if y_true.ndim == 2 else 'binary'
    return recall_score(y_true, preds, average=avg, zero_division=0)

def f1(output: torch.Tensor, labels: torch.Tensor, threshold: float = 0.5):
    y_true = _to_numpy(labels)
    y_pred_src = _to_numpy(output)

    if y_pred_src.ndim == 2 and y_pred_src.shape[1] > 1 and y_true.ndim == 1:
        preds = np.argmax(y_pred_src, axis=1)
        return f1_score(y_true, preds, average='macro', zero_division=0)

    probs = _maybe_probs(y_pred_src)
    preds = (probs >= threshold).astype(int)
    
    if y_true.ndim == 1 and preds.ndim == 2 and preds.shape[1] == 1:
        preds = _as_1d(preds)

    avg = 'macro' if y_true.ndim == 2 else 'binary'
    return f1_score(y_true, preds, average=avg, zero_division=0)

def accuracy(output: torch.Tensor, labels: torch.Tensor, threshold: float = 0.5):
    y_true = _to_numpy(labels)
    y_pred_src = _to_numpy(output)

    if y_pred_src.ndim == 2 and y_pred_src.shape[1] > 1 and y_true.ndim == 1:
        preds = np.argmax(y_pred_src, axis=1)
        return float((preds == y_true).mean())

    probs = _maybe_probs(y_pred_src)
    preds = (probs >= threshold).astype(int)

    if y_true.ndim == 1:
        if preds.ndim == 2 and preds.shape[1] == 1:
            preds = _as_1d(preds)
        return float((preds == y_true).mean())

    return float((preds == y_true).mean())

def auc(output, labels, average='macro'):
    output_np = output.detach().cpu().numpy()
    labels_np = labels.detach().cpu().numpy()

    if labels_np.ndim == 1:
        if output_np.ndim == 2 and output_np.shape[1] == 2:
            probs = F.softmax(torch.from_numpy(output_np), dim=1)[:, 1].numpy()
        else:
            probs = torch.sigmoid(torch.from_numpy(output_np)).numpy().reshape(-1)
        return roc_auc_score(labels_np, probs)

    probs = torch.sigmoid(torch.from_numpy(output_np)).numpy()
    return roc_auc_score(labels_np, probs, average=average)

def acquiretvt(dataset, trainsplit, labels, tvt_index_path):
    all_idx = np.load(tvt_index_path)
    all_idx = torch.tensor(all_idx, dtype=torch.long)
    N = all_idx.size(0)

    eps = 0.8
    n_train = int(np.ceil(N * float(trainsplit) - eps))

    if n_train < 0 or n_train > N:
        raise ValueError(f"Invalid train split: {n_train} out of {N}")

    rem = N - n_train
    n_val = n_test = int(np.floor(rem * 0.5))
    
    if n_train + n_val + n_test != N:
        raise RuntimeError(f"Splits do not sum to N: {n_train}+{n_val}+{n_test}!={N}")

    idx_train = all_idx[:n_train]
    idx_val   = all_idx[n_train:n_train + n_val]
    idx_test  = all_idx[n_train + n_val:]

    return idx_train, idx_val, idx_test

def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.tensor(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64),
        dtype=torch.long
    )
    values = torch.tensor(sparse_mx.data, dtype=torch.float32)
    shape = sparse_mx.shape
    return torch.sparse.FloatTensor(indices, values, torch.Size(shape))