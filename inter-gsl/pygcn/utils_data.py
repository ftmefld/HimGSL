import os
import networkx as nx
import numpy as np
import scipy.sparse as sp
import torch as th
from utils import sparse_mx_to_torch_sparse_tensor

def load_data(dataset_name, num_labels=None, *args):
    base_path = os.path.join('../new_data', dataset_name)
    edge_path = os.path.join(base_path, 'ecfp_graph_edges.txt')
    node_path = os.path.join(base_path, 'ecfp_node_feature_label.txt')

    with open(node_path) as f:
        header = f.readline().rstrip().split('\t')
    label_cols = header[2:]
    inferred_labels = len(label_cols)
    
    if num_labels is None or num_labels != inferred_labels:
        num_labels = inferred_labels

    node_feats = {}
    node_labels = {}
    with open(node_path) as f:
        f.readline() 
        for line in f:
            parts = line.rstrip().split('\t')
            idx = int(parts[0])
            feat = np.array(parts[1].split(','), dtype=np.float16)
            lbl_vals = [float(x) for x in parts[2:2 + num_labels]] 
            node_feats[idx] = feat
            node_labels[idx] = lbl_vals

    G = nx.DiGraph()
    with open(edge_path) as f:
        f.readline() 
        for line in f:
            src, dst = map(int, line.rstrip().split('\t'))
            if src not in G:
                G.add_node(src, features=node_feats[src], label=node_labels[src])
            if dst not in G:
                G.add_node(dst, features=node_feats[dst], label=node_labels[dst])
            G.add_edge(src, dst)

    adj = nx.adjacency_matrix(G, nodelist=sorted(G.nodes()))

    features = np.array([data['features'] for _, data in sorted(G.nodes(data=True))], dtype=np.float32)
    labels = np.array([data['label'] for _, data in sorted(G.nodes(data=True))], dtype=np.float32)

    adj = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)
    adj_self = adj + sp.eye(adj.shape[0])

    adj_norm = normalize_adj(adj_self)
    adj1 = sparse_mx_to_torch_sparse_tensor(adj_norm)

    features = th.FloatTensor(features)
    labels = th.FloatTensor(labels)

    features = features.cuda()
    adj1 = adj1.cuda()
    labels = labels.cuda()

    return adj1, features, labels

def normalize_adj(mx):
    rowsum = np.array(mx.sum(1)).flatten()
    inv_sqrt = np.power(rowsum, -0.5)
    inv_sqrt[np.isinf(inv_sqrt)] = 0.0
    mat_inv_sqrt = sp.diags(inv_sqrt)
    return mx.dot(mat_inv_sqrt).transpose().dot(mat_inv_sqrt)