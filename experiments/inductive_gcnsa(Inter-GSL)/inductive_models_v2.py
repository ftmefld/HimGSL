import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter


class InductiveMultiHeadAttention(nn.Module):
    """
    Multi-Head Attention supporting:
      1. Self-Attention over training molecules during training.
      2. Cross-Attention from unseen query molecules to cached training molecules during inference.
    Uses PyTorch scaled_dot_product_attention for memory efficiency and speed.
    """
    def __init__(self, input_dim: int, n_heads: int, output_dim: int = None, dropout: float = 0.0):
        super(InductiveMultiHeadAttention, self).__init__()
        self.input_dim = input_dim
        self.n_heads = n_heads
        self.d_k = input_dim // n_heads
        self.d_v = input_dim // n_heads
        self.output_dim = output_dim if output_dim is not None else input_dim
        self.dropout = dropout

        self.W_Q = nn.Linear(input_dim, self.d_k * self.n_heads, bias=False)
        self.W_K = nn.Linear(input_dim, self.d_k * self.n_heads, bias=False)
        self.W_V = nn.Linear(input_dim, self.d_v * self.n_heads, bias=False)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """Self-attention over X (used during training). X: [N, input_dim]"""
        N = X.size(0)
        Q = self.W_Q(X).view(N, self.n_heads, self.d_k).permute(1, 0, 2).unsqueeze(0)
        K = self.W_K(X).view(N, self.n_heads, self.d_k).permute(1, 0, 2).unsqueeze(0)
        V = self.W_V(X).view(N, self.n_heads, self.d_v).permute(1, 0, 2).unsqueeze(0)

        context = F.scaled_dot_product_attention(Q, K, V, dropout_p=self.dropout if self.training else 0.0)
        context = context.squeeze(0).permute(1, 0, 2).contiguous().view(N, self.n_heads * self.d_v)
        return context

    def forward_cross(self, Q_input: torch.Tensor, K_input: torch.Tensor, V_input: torch.Tensor) -> torch.Tensor:
        """
        Cross-attention: Query tokens attend to Key/Value tokens (used during inductive inference).
        Q_input: [B, input_dim] (unseen query molecules)
        K_input: [N_train, input_dim] (cached training molecules)
        V_input: [N_train, input_dim] (cached training molecules)
        Returns: [B, input_dim]
        """
        B = Q_input.size(0)
        N_tr = K_input.size(0)

        Q = self.W_Q(Q_input).view(B, self.n_heads, self.d_k).permute(1, 0, 2).unsqueeze(0)
        K = self.W_K(K_input).view(N_tr, self.n_heads, self.d_k).permute(1, 0, 2).unsqueeze(0)
        V = self.W_V(V_input).view(N_tr, self.n_heads, self.d_v).permute(1, 0, 2).unsqueeze(0)

        context = F.scaled_dot_product_attention(Q, K, V, dropout_p=self.dropout if self.training else 0.0)
        context = context.squeeze(0).permute(1, 0, 2).contiguous().view(B, self.n_heads * self.d_v)
        return context


class InductiveEncoderLayer(nn.Module):
    """
    Encoder layer replicating EncoderLayer1 from original GCNSA,
    augmented with forward_inductive for Query-to-Train cross-attention.
    """
    def __init__(self, input_dim: int, n_heads: int, dropout: float):
        super(InductiveEncoderLayer, self).__init__()
        self.attn = InductiveMultiHeadAttention(input_dim, n_heads, dropout=dropout)
        self.dropout = dropout

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """Self-attention forward pass (training)."""
        output = F.relu(self.attn(X))
        output = F.dropout(output, self.dropout, training=self.training)
        output = output + X
        output = F.relu(output)
        output = F.dropout(output, self.dropout, training=self.training)
        output = output + X
        return output

    def forward_inductive(self, X_query: torch.Tensor, X_train_cached: torch.Tensor) -> torch.Tensor:
        """Query-to-Train cross-attention forward pass (inductive inference)."""
        output = F.relu(self.attn.forward_cross(X_query, X_train_cached, X_train_cached))
        output = F.dropout(output, self.dropout, training=self.training)
        output = output + X_query
        output = F.relu(output)
        output = F.dropout(output, self.dropout, training=self.training)
        output = output + X_query
        return output


class InductiveStructureLearningV2(nn.Module):
    """
    Graph Structure Learning (GSL) module V2.
    - Multi-head cosine similarity accumulation (4 heads, clamped >= 0).
    - Dynamic thresholding and top-r retention.
    - Symmetrization and self-loops on training graph.
    - Symmetrically normalized query-to-train aggregation with compatible scaling.
    """
    def __init__(self, in_features: int, epsilon: float, nhid: int, dropout1: float, r: int, n_heads: int = 4, out_features: int = 8):
        super(InductiveStructureLearningV2, self).__init__()
        self.in_features = in_features
        self.epsilon = epsilon
        self.nhid = nhid
        self.dropout1 = dropout1
        self.r = r
        self.n_head = n_heads
        self.out_features = out_features

        self.weight1 = Parameter(torch.FloatTensor(in_features, out_features * n_heads))
        self.weight2 = Parameter(torch.FloatTensor(in_features, out_features * n_heads))
        self.weight3 = Parameter(torch.FloatTensor(in_features, nhid))
        self.reset_parameters()

    def reset_parameters(self):
        stdv1 = 1.0 / math.sqrt(self.weight1.size(1))
        self.weight1.data.uniform_(-stdv1, stdv1)
        stdv2 = 1.0 / math.sqrt(self.weight2.size(1))
        self.weight2.data.uniform_(-stdv2, stdv2)
        stdv3 = 1.0 / math.sqrt(self.weight3.size(1))
        self.weight3.data.uniform_(-stdv3, stdv3)

    def forward_train(self, X_train: torch.Tensor, depth: int = 1) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        GSL forward pass on training nodes only.
        Returns:
          output: [N_train, nhid]
          attention_norm: [N_train, N_train] symmetrically normalized learned adjacency
          deg_gsl_raw: [N_train] degree vector with self-loops
        """
        N = X_train.size(0)
        device = X_train.device

        inter_put1 = torch.mm(X_train, self.weight1)  # [N, n_head * out_features]
        inter_put2 = torch.mm(X_train, self.weight2)  # [N, n_head * out_features]
        inter_put3 = torch.mm(X_train, self.weight3)  # [N, nhid]

        adjacent = torch.zeros(N, N, device=device)
        inv_h = 1.0 / float(self.n_head)
        for h in range(self.n_head):
            input1 = inter_put1[:, h * self.out_features : (h + 1) * self.out_features]
            input2 = inter_put2[:, h * self.out_features : (h + 1) * self.out_features]
            u_h = F.normalize(input1, p=2, dim=1, eps=1e-8)
            v_h = F.normalize(input2, p=2, dim=1, eps=1e-8)
            adjacent = adjacent + torch.mm(u_h, v_h.t()) * inv_h

        adjacent = torch.clamp(adjacent, min=0.0)

        # Thresholding
        attention1 = torch.where(adjacent > self.epsilon, adjacent, torch.zeros(1, device=device))

        # Top-r selection
        k = min(self.r, N)
        topk_res = torch.topk(adjacent, k=k, dim=1, largest=True)
        attention2 = torch.zeros(N, N, device=device).scatter_(1, topk_res.indices, topk_res.values)

        attention = torch.maximum(attention1, attention2)
        attention[torch.isnan(attention)] = 0.0

        # Symmetrize
        attention = torch.maximum(attention, attention.t())

        # Self-loops
        attention = attention + torch.eye(N, device=device)

        # Degree and symmetric normalization
        deg = attention.sum(dim=1)
        deg_inv_sqrt = torch.pow(deg.clamp(min=1e-8), -0.5)
        deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
        attention_norm = deg_inv_sqrt.unsqueeze(1) * attention * deg_inv_sqrt.unsqueeze(0)
        attention_norm[torch.isnan(attention_norm)] = 0.0

        cur_h = inter_put3
        for _ in range(depth):
            cur_h = torch.mm(attention_norm, cur_h)
        output = F.dropout(cur_h, self.dropout1, training=self.training)
        return output, attention_norm, deg

    def forward_query(
        self,
        X_query: torch.Tensor,
        w2_tr_cached: torch.Tensor,
        w3_tr_cached: torch.Tensor,
        deg_gsl_tr_cached: torch.Tensor,
        w3_tr_prop1_cached: torch.Tensor = None,
        depth: int = 1
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Query-to-Train GSL forward pass for inductive inference.
        Uses compatible symmetric scaling with cached training degrees.
        """
        B = X_query.size(0)
        N_tr = w2_tr_cached.size(0)
        device = X_query.device

        inter_put1_q = torch.mm(X_query, self.weight1)
        inter_put3_q = torch.mm(X_query, self.weight3)

        adjacent_q = torch.zeros(B, N_tr, device=device)
        inv_h = 1.0 / float(self.n_head)
        for h in range(self.n_head):
            input1_q = inter_put1_q[:, h * self.out_features : (h + 1) * self.out_features]
            input2_tr = w2_tr_cached[:, h * self.out_features : (h + 1) * self.out_features]
            u_q = F.normalize(input1_q, p=2, dim=1, eps=1e-8)
            v_tr = F.normalize(input2_tr, p=2, dim=1, eps=1e-8)
            adjacent_q = adjacent_q + torch.mm(u_q, v_tr.t()) * inv_h

        adjacent_q = torch.clamp(adjacent_q, min=0.0)

        attention1_q = torch.where(adjacent_q > self.epsilon, adjacent_q, torch.zeros(1, device=device))

        k = min(self.r, N_tr)
        topk_res = torch.topk(adjacent_q, k=k, dim=1, largest=True)
        attention2_q = torch.zeros(B, N_tr, device=device).scatter_(1, topk_res.indices, topk_res.values)

        attention_q = torch.maximum(attention1_q, attention2_q)
        attention_q[torch.isnan(attention_q)] = 0.0

        # Query degree with self-loop
        deg_q = 1.0 + attention_q.sum(dim=1, keepdim=True)  # [B, 1]
        deg_q_inv_sqrt = torch.pow(deg_q.clamp(min=1e-8), -0.5)  # [B, 1]

        # Training degrees cached from forward_train
        deg_tr_inv_sqrt = torch.pow(deg_gsl_tr_cached.clamp(min=1e-8), -0.5).unsqueeze(0)  # [1, N_tr]

        # Symmetrically scaled aggregation
        self_wt = 1.0 / deg_q  # self-loop weight (D^{-1/2} * 1 * D^{-1/2})
        edge_wts = deg_q_inv_sqrt * attention_q * deg_tr_inv_sqrt

        cur_h_q = self_wt * inter_put3_q + torch.mm(edge_wts, w3_tr_cached)

        if depth == 2:
            if w3_tr_prop1_cached is None:
                raise ValueError("w3_tr_prop1_cached must be provided for depth=2 inductive query inference.")
            cur_h_q = self_wt * cur_h_q + torch.mm(edge_wts, w3_tr_prop1_cached)

        output_query = F.dropout(cur_h_q, self.dropout1, training=self.training)
        return output_query, attention_q


class InductiveGCNSAV2(nn.Module):
    """
    Inductive GCNSA V2 Architecture.
    Supports:
      - K = 1: Single-Topology Learned Graph + Self-Attention (Fixed graph inactive).
      - K = 2: Dual-Topology (Learned Graph + 1-Hop Active Fixed Jaccard Graph).
      - inter_gsl_propagation_depth = 1: Equal-depth-1 (1 propagation step in both branches).
      - inter_gsl_propagation_depth = 2: Equal-depth-2 (2 propagation steps in both branches).
      - Standalone Prediction Head: Query-independent classifier operating per molecule.
      - Zero cross-sample logit smoothing.
      - Compatible symmetric scaling for inductive query inference.
    """
    def __init__(
        self,
        nfeat: int = 1024,
        nhid: int = 512,
        nclass: int = 1,
        dropout1: float = 0.5,
        epsilon: float = 0.9,
        r: int = 3,
        K: int = 1,
        inter_gsl_propagation_depth: int = None
    ):
        super(InductiveGCNSAV2, self).__init__()
        self.nfeat = nfeat
        self.nhid = nhid
        self.nclass = nclass
        self.dropout1 = dropout1
        self.epsilon = epsilon
        self.r = r
        self.K = K
        self.inter_gsl_propagation_depth = inter_gsl_propagation_depth

        self.fc0 = nn.Linear(nfeat, nhid // 2)
        self.structurel = InductiveStructureLearningV2(
            in_features=nfeat,
            epsilon=epsilon,
            nhid=nhid,
            dropout1=dropout1,
            r=r,
            n_heads=4,
            out_features=8
        )
        self.modifiedt = InductiveEncoderLayer(nhid // 2, 4, dropout1)

        # Standalone Classifier Head (Query-Independent)
        # Directly compatible with HimGSL which replaces fc1 with Identity
        self.fc1 = nn.Linear(nhid * 2, nclass)

        # Cached training state for inductive inference
        self.train_cached_state = None

    def forward(
        self,
        feature: torch.Tensor,
        adj: torch.Tensor = None,
        K: int = None,
        inter_gsl_propagation_depth: int = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Training forward pass on the training graph only.
        feature: [N_train, nfeat]
        adj: [N_train, N_train] normalized training adjacency (active if K >= 2 or depth is set)
        """
        if inter_gsl_propagation_depth is not None:
            depth = inter_gsl_propagation_depth
        elif self.inter_gsl_propagation_depth is not None:
            depth = self.inter_gsl_propagation_depth
        else:
            depth = None

        if K is None:
            K = self.K

        y1 = F.relu(self.fc0(feature))
        y = F.dropout(y1, self.dropout1, training=self.training)
        x = self.modifiedt(y)
        z = torch.cat([x, y], dim=1)  # [N_train, nhid]

        if depth is not None:
            naz, attention, deg_gsl = self.structurel.forward_train(feature, depth=depth)
            cur_z = z
            for _ in range(depth):
                if adj is not None:
                    cur_z = torch.mm(adj, cur_z)
            aaz = cur_z
        else:
            naz, attention, deg_gsl = self.structurel.forward_train(feature, depth=1)
            # Fixed graph branch legacy fallback
            if K == 1 or adj is None:
                aaz = z  # 0-hop fixed graph propagation (inactive, single-topology control)
            elif K == 2:
                aaz = torch.mm(adj, z)  # 1-hop active fixed graph propagation
            else:
                # General K-hop
                cur_z = z
                for _ in range(K - 1):
                    cur_z = torch.mm(adj, cur_z)
                aaz = cur_z

        z3 = torch.cat([naz, aaz], dim=1)  # [N_train, 2 * nhid]
        z3 = F.dropout(z3, self.dropout1, training=self.training)

        # Query-independent classifier
        logits = self.fc1(z3)
        return logits, attention

    @torch.no_grad()
    def cache_train_state(
        self,
        X_train: torch.Tensor,
        adj_train: torch.Tensor = None,
        deg_fixed_train: torch.Tensor = None,
        K: int = None,
        inter_gsl_propagation_depth: int = None
    ):
        """
        Precomputes and caches frozen training graph representations.
        Called once before inductive evaluation.
        """
        if inter_gsl_propagation_depth is not None:
            depth = inter_gsl_propagation_depth
        elif self.inter_gsl_propagation_depth is not None:
            depth = self.inter_gsl_propagation_depth
        else:
            depth = None

        if K is None:
            K = self.K

        was_training = self.training
        self.eval()

        y1_tr = F.relu(self.fc0(X_train))
        y_tr = y1_tr
        x_tr = self.modifiedt(y_tr)
        z_tr = torch.cat([x_tr, y_tr], dim=1)

        # GSL precomputed keys and degrees
        w2_tr = torch.mm(X_train, self.structurel.weight2)
        w3_tr = torch.mm(X_train, self.structurel.weight3)
        _, attention_norm, deg_gsl_tr = self.structurel.forward_train(X_train, depth=1)

        w3_tr_prop1 = torch.mm(attention_norm, w3_tr)
        z_tr_prop1 = torch.mm(adj_train, z_tr) if adj_train is not None else z_tr

        # Fixed graph propagation cache
        if depth is not None:
            cur_z = z_tr
            for _ in range(depth):
                if adj_train is not None:
                    cur_z = torch.mm(adj_train, cur_z)
            aaz_tr = cur_z
        else:
            if K == 1 or adj_train is None:
                aaz_tr = z_tr
            elif K == 2:
                aaz_tr = torch.mm(adj_train, z_tr)
            else:
                cur_z = z_tr
                for _ in range(K - 1):
                    cur_z = torch.mm(adj_train, cur_z)
                aaz_tr = cur_z

        self.train_cached_state = {
            'X_train': X_train.detach(),
            'y_tr': y_tr.detach(),
            'z_tr': z_tr.detach(),
            'aaz_tr': aaz_tr.detach(),
            'w2_tr': w2_tr.detach(),
            'w3_tr': w3_tr.detach(),
            'w3_tr_prop1': w3_tr_prop1.detach(),
            'z_tr_prop1': z_tr_prop1.detach(),
            'deg_gsl_tr': deg_gsl_tr.detach(),
            'deg_fixed_tr': deg_fixed_train.detach() if deg_fixed_train is not None else None,
            'K': K,
            'inter_gsl_propagation_depth': depth
        }

        if was_training:
            self.train()

    def forward_inductive(
        self,
        X_query: torch.Tensor,
        K: int = None,
        inter_gsl_propagation_depth: int = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Inductive inference for unseen query molecules.
        Guarantees strict Query-to-Train information flow and exact O(1) query independence.
        """
        if self.train_cached_state is None:
            raise RuntimeError("Must call model.cache_train_state(X_train, adj_train) before inductive evaluation.")

        if inter_gsl_propagation_depth is not None:
            depth = inter_gsl_propagation_depth
        elif self.train_cached_state.get('inter_gsl_propagation_depth') is not None:
            depth = self.train_cached_state['inter_gsl_propagation_depth']
        elif self.inter_gsl_propagation_depth is not None:
            depth = self.inter_gsl_propagation_depth
        else:
            depth = None

        if K is None:
            K = self.train_cached_state['K']

        X_tr = self.train_cached_state['X_train']
        y_tr = self.train_cached_state['y_tr']
        z_tr = self.train_cached_state['z_tr']
        z_tr_prop1 = self.train_cached_state.get('z_tr_prop1')
        w2_tr = self.train_cached_state['w2_tr']
        w3_tr = self.train_cached_state['w3_tr']
        w3_tr_prop1 = self.train_cached_state.get('w3_tr_prop1')
        deg_gsl_tr = self.train_cached_state['deg_gsl_tr']
        deg_fixed_tr = self.train_cached_state['deg_fixed_tr']

        # 1. Project query features
        y1_q = F.relu(self.fc0(X_query))
        y_q = F.dropout(y1_q, self.dropout1, training=self.training)

        # 2. Query-to-Train Cross-Attention
        x_q = self.modifiedt.forward_inductive(y_q, y_tr)
        z_q = torch.cat([x_q, y_q], dim=1)  # [B, nhid]

        if depth is not None:
            naz_q, attention_q = self.structurel.forward_query(
                X_query, w2_tr, w3_tr, deg_gsl_tr,
                w3_tr_prop1_cached=w3_tr_prop1,
                depth=depth
            )

            inter_fixed = torch.mm(X_query, X_tr.t())
            cnt_q = X_query.sum(dim=1, keepdim=True)
            cnt_tr = X_tr.sum(dim=1, keepdim=True).t()
            denom = (cnt_q + cnt_tr - inter_fixed).clamp(min=1e-8)
            jacc_q = inter_fixed / denom
            adj_fixed_q = (jacc_q > 0.3).float()

            deg_fixed_q = 1.0 + adj_fixed_q.sum(dim=1, keepdim=True)  # [B, 1]
            deg_fixed_q_inv_sqrt = torch.pow(deg_fixed_q.clamp(min=1e-8), -0.5)

            if deg_fixed_tr is not None:
                deg_fixed_tr_inv_sqrt = torch.pow(deg_fixed_tr.clamp(min=1e-8), -0.5).unsqueeze(0)  # [1, N_tr]
            else:
                deg_fixed_tr_inv_sqrt = torch.ones(1, X_tr.size(0), device=X_query.device)

            self_wt = 1.0 / deg_fixed_q
            edge_wts = deg_fixed_q_inv_sqrt * adj_fixed_q * deg_fixed_tr_inv_sqrt

            cur_z_q = self_wt * z_q + torch.mm(edge_wts, z_tr)
            if depth == 2:
                if z_tr_prop1 is None:
                    raise ValueError("z_tr_prop1 must be provided for depth=2 query inference.")
                cur_z_q = self_wt * cur_z_q + torch.mm(edge_wts, z_tr_prop1)
            aaz_q = cur_z_q
        else:
            # 3. Query-to-Train GSL
            naz_q, attention_q = self.structurel.forward_query(X_query, w2_tr, w3_tr, deg_gsl_tr)

            # 4. Fixed Graph Branch legacy
            if K == 1:
                aaz_q = z_q  # 0-hop fixed graph propagation (inactive)
            elif K == 2:
                inter_fixed = torch.mm(X_query, X_tr.t())
                cnt_q = X_query.sum(dim=1, keepdim=True)
                cnt_tr = X_tr.sum(dim=1, keepdim=True).t()
                denom = (cnt_q + cnt_tr - inter_fixed).clamp(min=1e-8)
                jacc_q = inter_fixed / denom
                adj_fixed_q = (jacc_q > 0.3).float()

                deg_fixed_q = 1.0 + adj_fixed_q.sum(dim=1, keepdim=True)  # [B, 1]
                deg_fixed_q_inv_sqrt = torch.pow(deg_fixed_q.clamp(min=1e-8), -0.5)

                if deg_fixed_tr is not None:
                    deg_fixed_tr_inv_sqrt = torch.pow(deg_fixed_tr.clamp(min=1e-8), -0.5).unsqueeze(0)  # [1, N_tr]
                else:
                    deg_fixed_tr_inv_sqrt = torch.ones(1, X_tr.size(0), device=X_query.device)

                self_wt = 1.0 / deg_fixed_q
                edge_wts = deg_fixed_q_inv_sqrt * adj_fixed_q * deg_fixed_tr_inv_sqrt

                aaz_q = self_wt * z_q + torch.mm(edge_wts, z_tr)
            else:
                raise NotImplementedError(f"K > 2 not implemented for V2.")

        # 5. Combined Representation
        z3_q = torch.cat([naz_q, aaz_q], dim=1)  # [B, 2 * nhid]
        z3_q = F.dropout(z3_q, self.dropout1, training=self.training)

        # 6. Classifier Head (Query-Independent)
        logits_q = self.fc1(z3_q)
        return logits_q, attention_q

    @torch.no_grad()
    def predict_smiles(self, smiles_list: list[str]) -> np.ndarray:
        """Helper to predict from arbitrary SMILES strings."""
        from rdkit import Chem
        from rdkit.Chem import AllChem

        fps = []
        for smi in smiles_list:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                fps.append(np.zeros(self.nfeat, dtype=np.float32))
            else:
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=self.nfeat)
                fps.append(np.array(list(fp), dtype=np.float32))

        X_q = torch.tensor(np.array(fps), dtype=torch.float32, device=self.fc0.weight.device)
        logits, _ = self.forward_inductive(X_q)
        probs = torch.sigmoid(logits).cpu().numpy()
        return probs
