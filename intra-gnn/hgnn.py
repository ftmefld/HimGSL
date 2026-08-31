import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn.models import MLP
from featurization import BatchMolGraph

def index_select_ND(source: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    index_size = index.size()
    suffix_dim = source.size()[1:]
    final_size = index_size + suffix_dim
    target = source.index_select(dim=0, index=index.view(-1))
    target = target.view(final_size)
    return target

class HGNNEncoder(nn.Module):
    def __init__(self, atom_fdim, bond_fdim, hidden_size, depth, device):
        super(HGNNEncoder, self).__init__()
        self.atom_fdim = atom_fdim
        self.bond_fdim = bond_fdim
        self.hidden_size = hidden_size
        self.depth = depth
        self.device = device
        self.bias = False
        self.attention = True

        self.dropout_layer = nn.Dropout(p=0.1)
        self.act_func = nn.ReLU()
        self.cached_zero_vector = nn.Parameter(torch.zeros(self.hidden_size), requires_grad=False)

        self.W_i = nn.Linear(self.bond_fdim, self.hidden_size, bias=self.bias)
        self.W_h = nn.Linear(self.hidden_size, self.hidden_size, bias=self.bias)
        self.W_o = nn.Linear(self.atom_fdim + self.hidden_size, self.hidden_size)
        self.W_a = nn.Linear(self.hidden_size, self.hidden_size, bias=self.bias)
        self.W_b = nn.Linear(self.hidden_size, self.hidden_size)

    def forward(self, mol_graph):
        f_atoms, f_bonds, a2b, b2a, b2revb, a_scope, b_scope = mol_graph.get_components()
        
        f_atoms = f_atoms.to(self.device)
        f_bonds = f_bonds.to(self.device)
        a2b = a2b.to(self.device)
        b2a = b2a.to(self.device)
        b2revb = b2revb.to(self.device)

        inputs = self.W_i(f_bonds)
        message = self.act_func(inputs)

        for depth in range(self.depth - 1):
            nei_a_message = index_select_ND(message, a2b)
            a_message = nei_a_message.sum(dim=1)
            rev_message = message[b2revb]
            message = a_message[b2a] - rev_message

            message = self.W_h(message)
            message = self.act_func(inputs + message)
            message = self.dropout_layer(message)

        nei_a_message = index_select_ND(message, a2b)
        a_message = nei_a_message.sum(dim=1)
        a_input = torch.cat([f_atoms, a_message], dim=1)
        
        new_feature = []
        for i, (a_start, a_size) in enumerate(a_scope):
            if a_size == 0:
                new_feature.append(self.cached_zero_vector)
            else:
                cur_hiddens = a_input.narrow(0, a_start, a_size)
                mol_vec = cur_hiddens
                mol_vec = mol_vec.sum(dim=0) / a_size
                new_feature.append(mol_vec)
        new_feature = torch.stack(new_feature, dim=0)

        atom_hiddens = self.act_func(self.W_o(a_input))
        atom_hiddens = self.dropout_layer(atom_hiddens)

        mol_vecs = []
        for i, (a_start, a_size) in enumerate(a_scope):
            if a_size == 0:
                mol_vecs.append(self.cached_zero_vector)
            else:
                cur_hiddens = atom_hiddens.narrow(0, a_start, a_size)
                att_w = torch.matmul(self.W_a(cur_hiddens), cur_hiddens.t())
                att_w = F.softmax(att_w, dim=1)
                att_hiddens = torch.matmul(att_w, cur_hiddens)
                att_hiddens = self.act_func(self.W_b(att_hiddens))
                att_hiddens = self.dropout_layer(att_hiddens)
                mol_vec = (cur_hiddens + att_hiddens)
                mol_vec = mol_vec.sum(dim=0) / a_size
                mol_vecs.append(mol_vec)

        mol_vecs = torch.stack(mol_vecs, dim=0)
        return mol_vecs

class HGNN(nn.Module):
    def __init__(
        self,
        data_name: str,
        atom_fdim: int,
        bond_fdim: int,
        hidden_size: int = 256,
        depth: int = 5,
        device: str = "cpu",
        out_dim: int = 2,
    ):
        super().__init__()
        self.data_name = data_name
        self.device = device
        self.atom_fdim = atom_fdim
        self.bond_fdim = bond_fdim

        self.encoder = HGNNEncoder(
            atom_fdim=self.atom_fdim,
            bond_fdim=self.bond_fdim,
            hidden_size=hidden_size,
            depth=depth,
            device=device,
        )

        self.mlp = MLP([hidden_size, hidden_size, out_dim], dropout=0.1)

    def forward(self, batch, return_embeddings: bool = False):
        mol_batch = BatchMolGraph(
            batch.smi,
            atom_fdim=self.atom_fdim,
            bond_fdim=self.bond_fdim,
            data_name=self.data_name,
        )
        ligand_x = self.encoder(mol_batch)
        out = self.mlp(ligand_x)
        
        if return_embeddings:
            return out, ligand_x
        return out