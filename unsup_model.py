# unsup_model.py
# Encoder: GINEConv (edge-aware) + TopK pooling + attention readout.
# Decoder: predicts edge weight from node embeddings (MLP on [hi, hj, |hi-hj|, hi*hj]).
# Loss: MSE between predicted and true edge weights (in [-1,1]).

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, TopKPooling, GlobalAttention
from torch_geometric.nn.norm import BatchNorm

def mlp(in_ch, out_ch):
    return nn.Sequential(
        nn.Linear(in_ch, out_ch),
        nn.ReLU(inplace=True),
        nn.Linear(out_ch, out_ch),
    )

class GraphEncoder(nn.Module):
    def __init__(self, in_dim, hidden=128, edge_dim=1, pool_ratio=0.8, dropout=0.2):
        super().__init__()
        self.dropout = dropout

        self.edge_nn1 = mlp(edge_dim, hidden)
        self.conv1 = GINEConv(nn=mlp(in_dim, hidden), edge_dim=hidden)
        self.bn1 = BatchNorm(hidden)
        self.pool1 = TopKPooling(hidden, ratio=pool_ratio)

        self.edge_nn2 = mlp(edge_dim, hidden)
        self.conv2 = GINEConv(nn=mlp(hidden, hidden), edge_dim=hidden)
        self.bn2 = BatchNorm(hidden)
        self.pool2 = TopKPooling(hidden, ratio=pool_ratio)

        self.edge_nn3 = mlp(edge_dim, hidden)
        self.conv3 = GINEConv(nn=mlp(hidden, hidden), edge_dim=hidden)
        self.bn3 = BatchNorm(hidden)

        self.gate_nn = nn.Sequential(nn.Linear(hidden, 1))
        self.readout = GlobalAttention(gate_nn=self.gate_nn)  # graph embedding

    def forward(self, x, edge_index, edge_attr, batch):
        e1 = self.edge_nn1(edge_attr)
        x = self.conv1(x, edge_index, e1); x = self.bn1(x); x = F.relu(x); x = F.dropout(x, p=self.dropout, training=self.training)
        x, edge_index, edge_attr, batch, _, _ = self.pool1(x, edge_index, edge_attr, batch=batch)

        e2 = self.edge_nn2(edge_attr)
        x = self.conv2(x, edge_index, e2); x = self.bn2(x); x = F.relu(x); x = F.dropout(x, p=self.dropout, training=self.training)
        x, edge_index, edge_attr, batch, _, _ = self.pool2(x, edge_index, edge_attr, batch=batch)

        e3 = self.edge_nn3(edge_attr)
        x = self.conv3(x, edge_index, e3); x = self.bn3(x); x = F.relu(x)

        g = self.readout(x, batch)  # (B, hidden)
        return x, g, edge_index, edge_attr, batch

class EdgeDecoder(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        # MLP on concat of hi, hj, |hi-hj|, hi*hj  -> scalar in [-1,1] via tanh
        self.mlp = nn.Sequential(
            nn.Linear(hidden*4, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden//2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden//2, 1),
            nn.Tanh(),   # keep within [-1,1]
        )

    def forward(self, h, edge_index):
        i, j = edge_index[0], edge_index[1]
        hi, hj = h[i], h[j]
        feat = torch.cat([hi, hj, torch.abs(hi - hj), hi * hj], dim=-1)
        w = self.mlp(feat)
        return w  # (E,1)

class GraphAutoEncoder(nn.Module):
    def __init__(self, in_dim, hidden=128, pool_ratio=0.8, dropout=0.25):
        super().__init__()
        self.enc = GraphEncoder(in_dim, hidden=hidden, pool_ratio=pool_ratio, dropout=dropout)
        self.dec = EdgeDecoder(hidden=hidden)

    def forward(self, data):
        x, g, ei, ea, batch = self.enc(data.x, data.edge_index, data.edge_attr, data.batch)
        w_hat = self.dec(x, ei)
        return w_hat, ea, g  # predicted edges, true edges, graph embedding
