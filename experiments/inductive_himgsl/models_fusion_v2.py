import math
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter

# Ensure git-hgnn is on python path
HGNN_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'git-hgnn'))
if HGNN_DIR not in sys.path:
    sys.path.insert(0, HGNN_DIR)

from fhgnn import FHGNN


# ==============================================================================
# 1. Inductive Multi-Head Attention & Encoder Layer (Query-to-Train Cross-Attn)
# ==============================================================================
class InductiveMultiHeadAttention(nn.Module):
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
        """Self-attention over training graph nodes."""
        N = X.size(0)
        Q = self.W_Q(X).view(N, self.n_heads, self.d_k).permute(1, 0, 2).unsqueeze(0)
        K = self.W_K(X).view(N, self.n_heads, self.d_k).permute(1, 0, 2).unsqueeze(0)
        V = self.W_V(X).view(N, self.n_heads, self.d_v).permute(1, 0, 2).unsqueeze(0)

        context = F.scaled_dot_product_attention(Q, K, V, dropout_p=self.dropout if self.training else 0.0)
        context = context.squeeze(0).permute(1, 0, 2).contiguous().view(N, self.n_heads * self.d_v)
        return context

    def forward_cross(self, Q_input: torch.Tensor, K_input: torch.Tensor, V_input: torch.Tensor) -> torch.Tensor:
        """Cross-attention from unseen query molecules to cached training molecules."""
        B = Q_input.size(0)
        N_tr = K_input.size(0)

        Q = self.W_Q(Q_input).view(B, self.n_heads, self.d_k).permute(1, 0, 2).unsqueeze(0)
        K = self.W_K(K_input).view(N_tr, self.n_heads, self.d_k).permute(1, 0, 2).unsqueeze(0)
        V = self.W_V(V_input).view(N_tr, self.n_heads, self.d_v).permute(1, 0, 2).unsqueeze(0)

        context = F.scaled_dot_product_attention(Q, K, V, dropout_p=self.dropout if self.training else 0.0)
        context = context.squeeze(0).permute(1, 0, 2).contiguous().view(B, self.n_heads * self.d_v)
        return context


class InductiveEncoderLayer(nn.Module):
    def __init__(self, input_dim: int, n_heads: int, dropout: float):
        super(InductiveEncoderLayer, self).__init__()
        self.attn = InductiveMultiHeadAttention(input_dim, n_heads, dropout=dropout)
        self.dropout = dropout

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        output = F.relu(self.attn(X))
        output = F.dropout(output, self.dropout, training=self.training)
        output = output + X
        output = F.relu(output)
        output = F.dropout(output, self.dropout, training=self.training)
        output = output + X
        return output

    def forward_inductive(self, X_query: torch.Tensor, X_train_cached: torch.Tensor) -> torch.Tensor:
        output = F.relu(self.attn.forward_cross(X_query, X_train_cached, X_train_cached))
        output = F.dropout(output, self.dropout, training=self.training)
        output = output + X_query
        output = F.relu(output)
        output = F.dropout(output, self.dropout, training=self.training)
        output = output + X_query
        return output


# ==============================================================================
# 2. Inductive Graph Structure Learning (GSL V2 with compatible symmetric scaling)
# ==============================================================================
class InductiveStructureLearningV2(nn.Module):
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
        N = X_train.size(0)
        device = X_train.device

        inter_put1 = torch.mm(X_train, self.weight1)
        inter_put2 = torch.mm(X_train, self.weight2)
        inter_put3 = torch.mm(X_train, self.weight3)

        adjacent = torch.zeros(N, N, device=device)
        inv_h = 1.0 / float(self.n_head)
        for h in range(self.n_head):
            input1 = inter_put1[:, h * self.out_features : (h + 1) * self.out_features]
            input2 = inter_put2[:, h * self.out_features : (h + 1) * self.out_features]
            u_h = F.normalize(input1, p=2, dim=1, eps=1e-8)
            v_h = F.normalize(input2, p=2, dim=1, eps=1e-8)
            adjacent = adjacent + torch.mm(u_h, v_h.t()) * inv_h

        adjacent = torch.clamp(adjacent, min=0.0)
        attention1 = torch.where(adjacent > self.epsilon, adjacent, torch.zeros(1, device=device))

        k = min(self.r, N)
        topk_res = torch.topk(adjacent, k=k, dim=1, largest=True)
        attention2 = torch.zeros(N, N, device=device).scatter_(1, topk_res.indices, topk_res.values)

        attention = torch.maximum(attention1, attention2)
        attention[torch.isnan(attention)] = 0.0
        attention = torch.maximum(attention, attention.t())
        attention = attention + torch.eye(N, device=device)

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

        deg_q = 1.0 + attention_q.sum(dim=1, keepdim=True)
        deg_q_inv_sqrt = torch.pow(deg_q.clamp(min=1e-8), -0.5)
        deg_tr_inv_sqrt = torch.pow(deg_gsl_tr_cached.clamp(min=1e-8), -0.5).unsqueeze(0)

        self_wt = 1.0 / deg_q
        edge_wts = deg_q_inv_sqrt * attention_q * deg_tr_inv_sqrt

        cur_h_q = self_wt * inter_put3_q + torch.mm(edge_wts, w3_tr_cached)

        if depth == 2:
            if w3_tr_prop1_cached is None:
                raise ValueError("w3_tr_prop1_cached must be provided for depth=2 query inference.")
            cur_h_q = self_wt * cur_h_q + torch.mm(edge_wts, w3_tr_prop1_cached)

        output_query = F.dropout(cur_h_q, self.dropout1, training=self.training)
        return output_query, attention_q


# ==============================================================================
# 3. Inductive GCNSA V2 Encoder (1024-dim Representation, K=2 Dual-Topology)
# ==============================================================================
class InductiveGCNSAV2Encoder(nn.Module):
    def __init__(
        self,
        nfeat: int = 1024,
        nhid: int = 512,
        dropout1: float = 0.3,
        epsilon: float = 0.9,
        r: int = 3,
        K: int = 2,
        inter_gsl_propagation_depth: int = None
    ):
        super(InductiveGCNSAV2Encoder, self).__init__()
        self.nfeat = nfeat
        self.nhid = nhid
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

        # Standalone classification head removed from forward path as required
        self.cached_train_state = None

    def forward_train(
        self,
        feature: torch.Tensor,
        adj_norm: torch.Tensor = None,
        K: int = None,
        inter_gsl_propagation_depth: int = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass on training nodes only.
        Returns:
          z3: [N_train, 1024] = [naz, aaz]
          attention: learned adjacency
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
            # Configurable equal-depth propagation for both branches
            naz, attention, deg_gsl = self.structurel.forward_train(feature, depth=depth)
            cur_z = z
            for _ in range(depth):
                if adj_norm is not None:
                    cur_z = torch.mm(adj_norm, cur_z)
            aaz = cur_z
        else:
            # Legacy K fallback
            naz, attention, deg_gsl = self.structurel.forward_train(feature, depth=1)
            if K == 1 or adj_norm is None:
                aaz = z
            elif K == 2:
                aaz = torch.mm(adj_norm, z)
            else:
                cur_z = z
                for _ in range(K - 1):
                    cur_z = torch.mm(adj_norm, cur_z)
                aaz = cur_z

        z3 = torch.cat([naz, aaz], dim=1)  # [N_train, 2 * nhid = 1024]
        z3 = F.dropout(z3, self.dropout1, training=self.training)
        return z3, attention

    @torch.no_grad()
    def cache_train_state(
        self,
        X_train: torch.Tensor,
        adj_train_norm: torch.Tensor = None,
        deg_fixed_train: torch.Tensor = None,
        K: int = None,
        inter_gsl_propagation_depth: int = None
    ):
        """
        Caches detached, evaluation-mode representations of training nodes for query inference.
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

        w2_tr = torch.mm(X_train, self.structurel.weight2)
        w3_tr = torch.mm(X_train, self.structurel.weight3)
        _, attention_norm, deg_gsl_tr = self.structurel.forward_train(X_train, depth=1)

        # Precompute 1-step propagated training states for depth=2 query inference
        w3_tr_prop1 = torch.mm(attention_norm, w3_tr)
        z_tr_prop1 = torch.mm(adj_train_norm, z_tr) if adj_train_norm is not None else z_tr

        if depth is not None:
            cur_z = z_tr
            for _ in range(depth):
                if adj_train_norm is not None:
                    cur_z = torch.mm(adj_train_norm, cur_z)
            aaz_tr = cur_z
        else:
            if K == 1 or adj_train_norm is None:
                aaz_tr = z_tr
            elif K == 2:
                aaz_tr = torch.mm(adj_train_norm, z_tr)
            else:
                cur_z = z_tr
                for _ in range(K - 1):
                    cur_z = torch.mm(adj_train_norm, cur_z)
                aaz_tr = cur_z

        self.cached_train_state = {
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

    def invalidate_cache(self):
        self.cached_train_state = None

    def forward_inductive(
        self,
        X_query: torch.Tensor,
        K: int = None,
        inter_gsl_propagation_depth: int = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Query-to-Train inference for unseen query molecules.
        Guarantees zero query-to-query interaction.
        """
        if self.cached_train_state is None:
            raise RuntimeError("Train state cache is empty. Call model.cache_train_state() before inductive inference.")

        if inter_gsl_propagation_depth is not None:
            depth = inter_gsl_propagation_depth
        elif self.cached_train_state.get('inter_gsl_propagation_depth') is not None:
            depth = self.cached_train_state['inter_gsl_propagation_depth']
        elif self.inter_gsl_propagation_depth is not None:
            depth = self.inter_gsl_propagation_depth
        else:
            depth = None

        if K is None:
            K = self.cached_train_state['K']

        X_tr = self.cached_train_state['X_train']
        y_tr = self.cached_train_state['y_tr']
        z_tr = self.cached_train_state['z_tr']
        z_tr_prop1 = self.cached_train_state.get('z_tr_prop1')
        w2_tr = self.cached_train_state['w2_tr']
        w3_tr = self.cached_train_state['w3_tr']
        w3_tr_prop1 = self.cached_train_state.get('w3_tr_prop1')
        deg_gsl_tr = self.cached_train_state['deg_gsl_tr']
        deg_fixed_tr = self.cached_train_state['deg_fixed_tr']

        y1_q = F.relu(self.fc0(X_query))
        y_q = F.dropout(y1_q, self.dropout1, training=self.training)

        x_q = self.modifiedt.forward_inductive(y_q, y_tr)
        z_q = torch.cat([x_q, y_q], dim=1)

        if depth is not None:
            naz_q, attention_q = self.structurel.forward_query(
                X_query, w2_tr, w3_tr, deg_gsl_tr,
                w3_tr_prop1_cached=w3_tr_prop1,
                depth=depth
            )

            # Fixed similarity branch propagation
            inter_fixed = torch.mm(X_query, X_tr.t())
            cnt_q = X_query.sum(dim=1, keepdim=True)
            cnt_tr = X_tr.sum(dim=1, keepdim=True).t()
            denom = (cnt_q + cnt_tr - inter_fixed).clamp(min=1e-8)
            jacc_q = inter_fixed / denom
            adj_fixed_q = (jacc_q > 0.3).float()

            deg_fixed_q = 1.0 + adj_fixed_q.sum(dim=1, keepdim=True)
            deg_fixed_q_inv_sqrt = torch.pow(deg_fixed_q.clamp(min=1e-8), -0.5)

            if deg_fixed_tr is not None:
                deg_fixed_tr_inv_sqrt = torch.pow(deg_fixed_tr.clamp(min=1e-8), -0.5).unsqueeze(0)
            else:
                deg_fixed_tr_inv_sqrt = torch.ones(1, X_tr.size(0), device=X_query.device)

            self_wt = 1.0 / deg_fixed_q
            edge_wts = deg_fixed_q_inv_sqrt * adj_fixed_q * deg_fixed_tr_inv_sqrt

            # Step 1 propagation
            cur_z_q = self_wt * z_q + torch.mm(edge_wts, z_tr)

            if depth == 2:
                if z_tr_prop1 is None:
                    raise ValueError("z_tr_prop1 must be cached for depth=2 query inference.")
                cur_z_q = self_wt * cur_z_q + torch.mm(edge_wts, z_tr_prop1)

            aaz_q = cur_z_q
        else:
            # Legacy K fallback
            naz_q, attention_q = self.structurel.forward_query(X_query, w2_tr, w3_tr, deg_gsl_tr)

            if K == 1:
                aaz_q = z_q
            elif K == 2:
                inter_fixed = torch.mm(X_query, X_tr.t())
                cnt_q = X_query.sum(dim=1, keepdim=True)
                cnt_tr = X_tr.sum(dim=1, keepdim=True).t()
                denom = (cnt_q + cnt_tr - inter_fixed).clamp(min=1e-8)
                jacc_q = inter_fixed / denom
                adj_fixed_q = (jacc_q > 0.3).float()

                deg_fixed_q = 1.0 + adj_fixed_q.sum(dim=1, keepdim=True)
                deg_fixed_q_inv_sqrt = torch.pow(deg_fixed_q.clamp(min=1e-8), -0.5)

                if deg_fixed_tr is not None:
                    deg_fixed_tr_inv_sqrt = torch.pow(deg_fixed_tr.clamp(min=1e-8), -0.5).unsqueeze(0)
                else:
                    deg_fixed_tr_inv_sqrt = torch.ones(1, X_tr.size(0), device=X_query.device)

                self_wt = 1.0 / deg_fixed_q
                edge_wts = deg_fixed_q_inv_sqrt * adj_fixed_q * deg_fixed_tr_inv_sqrt

                aaz_q = self_wt * z_q + torch.mm(edge_wts, z_tr)
            else:
                raise NotImplementedError(f"K > 2 not implemented for V2.")

        z3_q = torch.cat([naz_q, aaz_q], dim=1)
        z3_q = F.dropout(z3_q, self.dropout1, training=self.training)
        return z3_q, attention_q


# ==============================================================================
# 4. FPN (Physicochemical Descriptors Neural Network)
# ==============================================================================
class FPN(nn.Module):
    def __init__(self, fp_dim: int = 299, hidden_dim_fpn: int = 64, dropout_fpn: float = 0.5):
        super(FPN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(fp_dim, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(dropout_fpn),
            nn.Linear(256, hidden_dim_fpn),
            nn.BatchNorm1d(hidden_dim_fpn),
            nn.SiLU()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ==============================================================================
# 5. Gated Bilinear Transformer Fusion (HimGSL V2 Full Architecture)
# ==============================================================================
class GatedBilinearTransformerFusionV2(nn.Module):
    def __init__(
        self,
        gcnsa_model: InductiveGCNSAV2Encoder,
        hgnn_model: FHGNN,
        fpn_model: FPN,
        gcnsa_dim: int = 1024,
        hgnn_dim: int = 512,
        fpn_dim: int = 64,
        out_dim: int = 1,
        hidden_dim: int = 64,
        dropout_rate: float = 0.5
    ):
        super(GatedBilinearTransformerFusionV2, self).__init__()
        self.gcnsa = gcnsa_model
        self.hgnn = hgnn_model
        self.fpn = fpn_model

        # Projection layers
        self.proj_g = nn.Linear(gcnsa_dim, hidden_dim)
        self.proj_h = nn.Linear(hgnn_dim, hidden_dim)
        self.proj_f = nn.Linear(fpn_dim, hidden_dim)

        # Batch Normalization
        self.bn_g = nn.BatchNorm1d(hidden_dim)
        self.bn_h = nn.BatchNorm1d(hidden_dim)
        self.bn_f = nn.BatchNorm1d(hidden_dim)

        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout_rate)

        # Bilinear interaction between HGNN and GCNSA representations
        self.bilinear = nn.Bilinear(hidden_dim, hidden_dim, hidden_dim * 2)

        # Gate mechanism
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.Sigmoid()
        )

        # Final MLP Classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 3, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, out_dim)
        )

    def fuse_and_predict(self, emb_g: torch.Tensor, emb_h: torch.Tensor, raw_desc: torch.Tensor) -> torch.Tensor:
        """
        Fuses representations from all three branches:
          emb_g: [B, 1024] GCNSA embeddings
          emb_h: [B, 512] HGNN embeddings
          raw_desc: [B, descriptor_dim] Preprocessed RDKit descriptors
        """
        proj_emb_g = self.proj_g(emb_g)
        proj_emb_h = self.proj_h(emb_h)
        fpn_features = self.fpn(raw_desc)
        proj_emb_f = self.proj_f(fpn_features)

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

    def freeze_backbones(self, freeze_intra: bool = True):
        """Stage 1: Freeze GCNSA and optionally HGNN backbones in evaluation mode."""
        for p in self.gcnsa.parameters():
            p.requires_grad = False
        self.gcnsa.eval()
        if freeze_intra:
            for p in self.hgnn.parameters():
                p.requires_grad = False
            self.hgnn.eval()
        else:
            for p in self.hgnn.parameters():
                p.requires_grad = True
            self.hgnn.train()

    def unfreeze_backbones(self):
        """Stage 2: Unfreeze GCNSA and HGNN backbones for end-to-end fine-tuning."""
        for p in self.gcnsa.parameters():
            p.requires_grad = True
        for p in self.hgnn.parameters():
            p.requires_grad = True
        self.gcnsa.train()
        self.hgnn.train()


class BilinearNoGateFusionV2(nn.Module):
    """
    Reviewer R3-12 Ablation A (Legacy BatchNorm Mode):
    Bilinear interaction WITHOUT Sigmoid Gating.
    """
    def __init__(
        self,
        gcnsa_model: InductiveGCNSAV2Encoder,
        hgnn_model: FHGNN,
        fpn_model: FPN,
        gcnsa_dim: int = 1024,
        hgnn_dim: int = 512,
        fpn_dim: int = 64,
        out_dim: int = 1,
        hidden_dim: int = 64,
        dropout_rate: float = 0.5,
        param_matched: bool = False
    ):
        super(BilinearNoGateFusionV2, self).__init__()
        self.gcnsa = gcnsa_model
        self.hgnn = hgnn_model
        self.fpn = fpn_model
        self.param_matched = param_matched
        self.fusion_type = "bilinear_no_gate"

        # Projection layers
        self.proj_g = nn.Linear(gcnsa_dim, hidden_dim)
        self.proj_h = nn.Linear(hgnn_dim, hidden_dim)
        self.proj_f = nn.Linear(fpn_dim, hidden_dim)

        # Batch Normalization
        self.bn_g = nn.BatchNorm1d(hidden_dim)
        self.bn_h = nn.BatchNorm1d(hidden_dim)
        self.bn_f = nn.BatchNorm1d(hidden_dim)

        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout_rate)

        # Bilinear interaction preserved
        self.bilinear = nn.Bilinear(hidden_dim, hidden_dim, hidden_dim * 2)

        if self.param_matched:
            # Matches exact 16,512 parameters of removed gate
            self.proj_bilinear = nn.Linear(hidden_dim * 2, hidden_dim * 2)

        # Final MLP Classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 3, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, out_dim)
        )

    def fuse_and_predict(self, emb_g: torch.Tensor, emb_h: torch.Tensor, raw_desc: torch.Tensor) -> torch.Tensor:
        proj_emb_g = self.proj_g(emb_g)
        proj_emb_h = self.proj_h(emb_h)
        fpn_features = self.fpn(raw_desc)
        proj_emb_f = self.proj_f(fpn_features)

        x3 = self.dropout(self.act(self.bn_f(proj_emb_f)))

        bilinear_interaction = self.bilinear(proj_emb_h, proj_emb_g)

        if self.param_matched:
            fused_graph = self.proj_bilinear(bilinear_interaction)
        else:
            fused_graph = bilinear_interaction

        z_combined = torch.cat([fused_graph, x3], dim=1)
        logits = self.classifier(z_combined)
        return logits

    def freeze_backbones(self, freeze_intra: bool = True):
        for p in self.gcnsa.parameters():
            p.requires_grad = False
        self.gcnsa.eval()
        if freeze_intra:
            for p in self.hgnn.parameters():
                p.requires_grad = False
            self.hgnn.eval()
        else:
            for p in self.hgnn.parameters():
                p.requires_grad = True
            self.hgnn.train()

    def unfreeze_backbones(self):
        for p in self.gcnsa.parameters():
            p.requires_grad = True
        for p in self.hgnn.parameters():
            p.requires_grad = True
        self.gcnsa.train()
        self.hgnn.train()


class GateNoBilinearFusionV2(nn.Module):
    """
    Reviewer R3-12 Ablation B (Legacy BatchNorm Mode):
    Sigmoid Gating WITHOUT Bilinear Interaction.
    """
    def __init__(
        self,
        gcnsa_model: InductiveGCNSAV2Encoder,
        hgnn_model: FHGNN,
        fpn_model: FPN,
        gcnsa_dim: int = 1024,
        hgnn_dim: int = 512,
        fpn_dim: int = 64,
        out_dim: int = 1,
        hidden_dim: int = 64,
        dropout_rate: float = 0.5,
        param_matched: bool = False
    ):
        super(GateNoBilinearFusionV2, self).__init__()
        self.gcnsa = gcnsa_model
        self.hgnn = hgnn_model
        self.fpn = fpn_model
        self.param_matched = param_matched
        self.fusion_type = "gate_no_bilinear"

        # Projection layers
        self.proj_g = nn.Linear(gcnsa_dim, hidden_dim)
        self.proj_h = nn.Linear(hgnn_dim, hidden_dim)
        self.proj_f = nn.Linear(fpn_dim, hidden_dim)

        # Batch Normalization
        self.bn_g = nn.BatchNorm1d(hidden_dim)
        self.bn_h = nn.BatchNorm1d(hidden_dim)
        self.bn_f = nn.BatchNorm1d(hidden_dim)

        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout_rate)

        if self.param_matched:
            # Meaningful non-bilinear projection capacity (524,408 vs 524,416 parameters)
            d_mid = 2040
            self.proj_non_bilinear = nn.Sequential(
                nn.Linear(hidden_dim * 2, d_mid),
                nn.SiLU(),
                nn.Linear(d_mid, hidden_dim * 2),
            )

        # Gate mechanism preserved
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.Sigmoid()
        )

        # Final MLP Classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 3, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, out_dim)
        )

    def fuse_and_predict(self, emb_g: torch.Tensor, emb_h: torch.Tensor, raw_desc: torch.Tensor) -> torch.Tensor:
        proj_emb_g = self.proj_g(emb_g)
        proj_emb_h = self.proj_h(emb_h)
        fpn_features = self.fpn(raw_desc)
        proj_emb_f = self.proj_f(fpn_features)

        x1 = self.dropout(self.act(self.bn_h(proj_emb_h)))
        x2 = self.dropout(self.act(self.bn_g(proj_emb_g)))
        x3 = self.dropout(self.act(self.bn_f(proj_emb_f)))

        x12_concat = torch.cat([x1, x2], dim=1)

        non_bilinear_feat = torch.cat([proj_emb_h, proj_emb_g], dim=1)
        if self.param_matched:
            gate_in = self.proj_non_bilinear(non_bilinear_feat)
        else:
            gate_in = non_bilinear_feat

        gate_value = self.gate(gate_in)
        gated_x12 = x12_concat * gate_value

        z_combined = torch.cat([gated_x12, x3], dim=1)
        logits = self.classifier(z_combined)
        return logits

    def freeze_backbones(self, freeze_intra: bool = True):
        for p in self.gcnsa.parameters():
            p.requires_grad = False
        self.gcnsa.eval()
        if freeze_intra:
            for p in self.hgnn.parameters():
                p.requires_grad = False
            self.hgnn.eval()
        else:
            for p in self.hgnn.parameters():
                p.requires_grad = True
            self.hgnn.train()

    def unfreeze_backbones(self):
        for p in self.gcnsa.parameters():
            p.requires_grad = True
        for p in self.hgnn.parameters():
            p.requires_grad = True
        self.gcnsa.train()
        self.hgnn.train()


class ConcatenationFusionV2(nn.Module):
    """
    Reviewer R3-12 (Legacy BatchNorm Mode):
    Direct Concatenation Fusion Baseline.
    """
    def __init__(
        self,
        gcnsa_model: InductiveGCNSAV2Encoder,
        hgnn_model: FHGNN,
        fpn_model: FPN,
        gcnsa_dim: int = 1024,
        hgnn_dim: int = 512,
        fpn_dim: int = 64,
        out_dim: int = 1,
        hidden_dim: int = 64,
        dropout_rate: float = 0.5,
        param_matched: bool = False
    ):
        super(ConcatenationFusionV2, self).__init__()
        self.gcnsa = gcnsa_model
        self.hgnn = hgnn_model
        self.fpn = fpn_model
        self.param_matched = param_matched
        self.fusion_type = "concatenation"

        self.proj_g = nn.Linear(gcnsa_dim, hidden_dim)
        self.proj_h = nn.Linear(hgnn_dim, hidden_dim)
        self.proj_f = nn.Linear(fpn_dim, hidden_dim)

        self.bn_g = nn.BatchNorm1d(hidden_dim)
        self.bn_h = nn.BatchNorm1d(hidden_dim)
        self.bn_f = nn.BatchNorm1d(hidden_dim)

        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout_rate)

        if self.param_matched:
            d_mid = 2104
            self.proj_param_matched = nn.Sequential(
                nn.Linear(hidden_dim * 2, d_mid),
                nn.SiLU(),
                nn.Linear(d_mid, hidden_dim * 2),
            )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 3, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, out_dim)
        )

    def fuse_and_predict(self, emb_g: torch.Tensor, emb_h: torch.Tensor, raw_desc: torch.Tensor) -> torch.Tensor:
        proj_emb_g = self.proj_g(emb_g)
        proj_emb_h = self.proj_h(emb_h)
        fpn_features = self.fpn(raw_desc)
        proj_emb_f = self.proj_f(fpn_features)

        x1 = self.dropout(self.act(self.bn_h(proj_emb_h)))
        x2 = self.dropout(self.act(self.bn_g(proj_emb_g)))
        x3 = self.dropout(self.act(self.bn_f(proj_emb_f)))

        x12 = torch.cat([x1, x2], dim=1)
        if self.param_matched:
            x12 = self.proj_param_matched(x12)

        z_combined = torch.cat([x12, x3], dim=1)
        logits = self.classifier(z_combined)
        return logits

    def freeze_backbones(self, freeze_intra: bool = True):
        for p in self.gcnsa.parameters():
            p.requires_grad = False
        self.gcnsa.eval()
        if freeze_intra:
            for p in self.hgnn.parameters():
                p.requires_grad = False
            self.hgnn.eval()
        else:
            for p in self.hgnn.parameters():
                p.requires_grad = True
            self.hgnn.train()

    def unfreeze_backbones(self):
        for p in self.gcnsa.parameters():
            p.requires_grad = True
        for p in self.hgnn.parameters():
            p.requires_grad = True
        self.gcnsa.train()
        self.hgnn.train()


class WeightedSumFusionV2(nn.Module):
    """
    Reviewer R3-12 (Legacy BatchNorm Mode):
    Weighted Summation Fusion Baseline.
    """
    def __init__(
        self,
        gcnsa_model: InductiveGCNSAV2Encoder,
        hgnn_model: FHGNN,
        fpn_model: FPN,
        gcnsa_dim: int = 1024,
        hgnn_dim: int = 512,
        fpn_dim: int = 64,
        out_dim: int = 1,
        hidden_dim: int = 64,
        dropout_rate: float = 0.5,
        param_matched: bool = False
    ):
        super(WeightedSumFusionV2, self).__init__()
        self.gcnsa = gcnsa_model
        self.hgnn = hgnn_model
        self.fpn = fpn_model
        self.param_matched = param_matched
        self.fusion_type = "weighted_sum"

        self.proj_g = nn.Linear(gcnsa_dim, hidden_dim)
        self.proj_h = nn.Linear(hgnn_dim, hidden_dim)
        self.proj_f = nn.Linear(fpn_dim, hidden_dim)

        self.bn_g = nn.BatchNorm1d(hidden_dim)
        self.bn_h = nn.BatchNorm1d(hidden_dim)
        self.bn_f = nn.BatchNorm1d(hidden_dim)

        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout_rate)

        self.weights = nn.Parameter(torch.zeros(2))
        self.proj_graph = nn.Linear(hidden_dim, hidden_dim * 2)

        if self.param_matched:
            d_mid = 2071
            self.proj_param_matched = nn.Sequential(
                nn.Linear(hidden_dim * 2, d_mid),
                nn.SiLU(),
                nn.Linear(d_mid, hidden_dim * 2),
            )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 3, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, out_dim)
        )

    def fuse_and_predict(self, emb_g: torch.Tensor, emb_h: torch.Tensor, raw_desc: torch.Tensor) -> torch.Tensor:
        proj_emb_g = self.proj_g(emb_g)
        proj_emb_h = self.proj_h(emb_h)
        fpn_features = self.fpn(raw_desc)
        proj_emb_f = self.proj_f(fpn_features)

        x1 = self.dropout(self.act(self.bn_h(proj_emb_h)))
        x2 = self.dropout(self.act(self.bn_g(proj_emb_g)))
        x3 = self.dropout(self.act(self.bn_f(proj_emb_f)))

        alpha = F.softmax(self.weights, dim=0)
        s = alpha[0] * x1 + alpha[1] * x2
        x12 = self.proj_graph(s)

        if self.param_matched:
            x12 = self.proj_param_matched(x12)

        z_combined = torch.cat([x12, x3], dim=1)
        logits = self.classifier(z_combined)
        return logits

    def freeze_backbones(self, freeze_intra: bool = True):
        for p in self.gcnsa.parameters():
            p.requires_grad = False
        self.gcnsa.eval()
        if freeze_intra:
            for p in self.hgnn.parameters():
                p.requires_grad = False
            self.hgnn.eval()
        else:
            for p in self.hgnn.parameters():
                p.requires_grad = True
            self.hgnn.train()

    def unfreeze_backbones(self):
        for p in self.gcnsa.parameters():
            p.requires_grad = True
        for p in self.hgnn.parameters():
            p.requires_grad = True
        self.gcnsa.train()
        self.hgnn.train()


class AttentionFusionV2(nn.Module):
    """
    Reviewer R3-12 (Legacy BatchNorm Mode):
    Single-Head Attention Fusion Baseline.
    """
    def __init__(
        self,
        gcnsa_model: InductiveGCNSAV2Encoder,
        hgnn_model: FHGNN,
        fpn_model: FPN,
        gcnsa_dim: int = 1024,
        hgnn_dim: int = 512,
        fpn_dim: int = 64,
        out_dim: int = 1,
        hidden_dim: int = 64,
        dropout_rate: float = 0.5,
        param_matched: bool = False
    ):
        super(AttentionFusionV2, self).__init__()
        self.gcnsa = gcnsa_model
        self.hgnn = hgnn_model
        self.fpn = fpn_model
        self.param_matched = param_matched
        self.fusion_type = "single_head_attention"

        self.proj_g = nn.Linear(gcnsa_dim, hidden_dim)
        self.proj_h = nn.Linear(hgnn_dim, hidden_dim)
        self.proj_f = nn.Linear(fpn_dim, hidden_dim)

        self.bn_g = nn.BatchNorm1d(hidden_dim)
        self.bn_h = nn.BatchNorm1d(hidden_dim)
        self.bn_f = nn.BatchNorm1d(hidden_dim)

        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout_rate)

        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=1, dropout=dropout_rate, batch_first=True
        )

        if self.param_matched:
            d_mid = 2040
            self.proj_param_matched = nn.Sequential(
                nn.Linear(hidden_dim * 2, d_mid),
                nn.SiLU(),
                nn.Linear(d_mid, hidden_dim * 2),
            )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 3, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, out_dim)
        )

    def fuse_and_predict(self, emb_g: torch.Tensor, emb_h: torch.Tensor, raw_desc: torch.Tensor) -> torch.Tensor:
        proj_emb_g = self.proj_g(emb_g)
        proj_emb_h = self.proj_h(emb_h)
        fpn_features = self.fpn(raw_desc)
        proj_emb_f = self.proj_f(fpn_features)

        x1 = self.dropout(self.act(self.bn_h(proj_emb_h)))
        x2 = self.dropout(self.act(self.bn_g(proj_emb_g)))
        x3 = self.dropout(self.act(self.bn_f(proj_emb_f)))

        tokens = torch.stack([x1, x2], dim=1)
        attn_out, _ = self.attn(tokens, tokens, tokens)
        tokens_out = tokens + attn_out
        x12 = tokens_out.reshape(tokens_out.size(0), -1)

        if self.param_matched:
            x12 = self.proj_param_matched(x12)

        z_combined = torch.cat([x12, x3], dim=1)
        logits = self.classifier(z_combined)
        return logits

    def freeze_backbones(self, freeze_intra: bool = True):
        for p in self.gcnsa.parameters():
            p.requires_grad = False
        self.gcnsa.eval()
        if freeze_intra:
            for p in self.hgnn.parameters():
                p.requires_grad = False
            self.hgnn.eval()
        else:
            for p in self.hgnn.parameters():
                p.requires_grad = True
            self.hgnn.train()

    def unfreeze_backbones(self):
        for p in self.gcnsa.parameters():
            p.requires_grad = True
        for p in self.hgnn.parameters():
            p.requires_grad = True
        self.gcnsa.train()
        self.hgnn.train()


# ==============================================================================
# 6. Loss Function: Masked Focal Loss
# ==============================================================================
class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 1.0, gamma: float = 2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1.0 - pt) ** self.gamma * bce_loss
        focal_loss = torch.where(valid_mask, focal_loss, torch.zeros_like(focal_loss))
        denom = torch.sum(valid_mask) + 1e-8
        return torch.sum(focal_loss) / denom
