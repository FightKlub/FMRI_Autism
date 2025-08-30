# unsup_dataset.py
# Version-robust loader for NPZ (and optional PT) graphs.
# Produces a unique undirected edge set (i<j) with mean weight.

from pathlib import Path
import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.utils import remove_self_loops

def _dedupe_to_undirected(ei: torch.Tensor, ew: torch.Tensor, num_nodes: int):
    """
    Collapse directed edges to a unique undirected set:
      - canonical pair = (min(i,j), max(i,j))
      - if both directions exist, take the MEAN weight
      - return tensors: edge_index (2,E), edge_attr (E,1)
    """
    # to numpy
    i = ei[0].cpu().numpy()
    j = ei[1].cpu().numpy()
    w = ew.view(-1).cpu().numpy()

    a = np.minimum(i, j)
    b = np.maximum(i, j)
    pairs = np.stack([a, b], axis=1)

    # unique pairs and mean aggregation
    uniq, inv = np.unique(pairs, axis=0, return_inverse=True)
    sums = np.zeros(len(uniq), dtype=np.float64)
    cnts = np.zeros(len(uniq), dtype=np.int64)
    np.add.at(sums, inv, w)
    np.add.at(cnts, inv, 1)
    means = sums / np.maximum(cnts, 1)

    # back to tensors
    ei_u = torch.from_numpy(uniq.T).long()           # (2, E)
    ew_u = torch.from_numpy(means).float().view(-1, 1)  # (E, 1)
    return ei_u, ew_u

def _data_from_npz(npz_path: Path) -> Data:
    arr = np.load(npz_path, allow_pickle=True)
    x  = torch.from_numpy(arr["x"]).float()                     # (N, F)
    ei = torch.from_numpy(arr["edge_index"]).long()             # (2, E)
    ew = torch.from_numpy(arr["edge_weight"]).float().view(-1, 1)  # (E, 1) in [-1,1]

    # remove self-loops
    ei, ew = remove_self_loops(ei, ew)

    # collapse to unique undirected edges with mean weight
    ei, ew = _dedupe_to_undirected(ei, ew, num_nodes=x.size(0))
    return Data(x=x, edge_index=ei, edge_attr=ew)

def _safe_load_pt(pt_path: Path) -> Data:
    # Only use if you really want to load .pt graphs (created by you).
    data: Data = torch.load(pt_path, weights_only=False)
    if getattr(data, "edge_attr", None) is None and getattr(data, "edge_weight", None) is not None:
        data.edge_attr = data.edge_weight.view(-1, 1).float()
        delattr(data, "edge_weight")
    # remove self-loops then make unique undirected
    ei, ew = remove_self_loops(data.edge_index, data.edge_attr)
    ei, ew = _dedupe_to_undirected(ei, ew, num_nodes=data.num_nodes)
    return Data(x=data.x.float(), edge_index=ei.long(), edge_attr=ew.float())

def load_graph_list(graphs_root: Path, prefer_npz: bool = True):
    """
    Returns: list[Data], subjects (list[str])
    prefer_npz=True -> use graphs_npz/*.npz (recommended).
    """
    graphs_root = Path(graphs_root)
    npz_dir = graphs_root / "graphs_npz"
    pt_dir  = graphs_root / "graphs_pyg"

    files = sorted(npz_dir.glob("*.npz")) if prefer_npz else sorted(pt_dir.glob("*.pt"))
    if not files:
        alt = sorted((pt_dir if prefer_npz else npz_dir).glob("*." + ("pt" if prefer_npz else "npz")))
        if alt:
            files, prefer_npz = alt, not prefer_npz
        else:
            raise SystemExit(f"No graph files found in {npz_dir} or {pt_dir}")

    data_list, subs = [], []
    for f in files:
        data = _data_from_npz(f) if prefer_npz else _safe_load_pt(f)
        data.subject = f.stem
        data_list.append(data); subs.append(f.stem)
    return data_list, subs
