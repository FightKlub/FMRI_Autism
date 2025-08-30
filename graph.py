# build_graphs_schaefer200.py
# Step 3: Convert FC matrices to graphs (nodes=ROIs, edges=weighted correlations)
# Outputs:
#   graphs_npz/<sub>.npz  -> edge_index (2,E), edge_weight (E,), x (N,F), roi_order (list[str])
#   (optional) graphs_pyg/<sub>.pt -> PyG Data objects if torch_geometric is installed
#
# Usage (PowerShell):
#   python build_graphs_schaefer200.py `
#     --fc_dir "C:\Users\jerom\OneDrive\Desktop\UM_1\fc_results\fc" `
#     --out_dir "C:\Users\jerom\OneDrive\Desktop\UM_1\fc_results" `
#     --keep_ratio 0.15

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from nilearn import datasets

def yeo7_onehot(label_names):
    """Map Schaefer-200 label string -> 7-network one-hot (Vis, SomMot, DorsAttn, SalVentAttn, Limbic, Cont, Default)."""
    nets = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]
    X = np.zeros((len(label_names), len(nets)), dtype=np.float32)
    for i, name in enumerate(label_names):
        hit = -1
        for j, tag in enumerate(nets):
            if f"_{tag}_" in name:
                hit = j; break
        if hit >= 0:
            X[i, hit] = 1.0
    return X

def make_node_features(A, labels):
    """
    Basic, informative node features that don't depend on raw time-series (which we standardized):
      - strength_abs: sum |w_ij|
      - strength_pos: sum max(w_ij, 0)
      - strength_neg: sum |min(w_ij, 0)|
      - + 7-network one-hot (from label names)
    Result: (N, 3+7) float32
    """
    A = A.copy()
    np.fill_diagonal(A, 0.0)
    strength_abs = np.sum(np.abs(A), axis=1, keepdims=True)
    strength_pos = np.sum(np.clip(A, 0, None), axis=1, keepdims=True)
    strength_neg = np.sum(np.abs(np.clip(A, None, 0)), axis=1, keepdims=True)
    onehot = yeo7_onehot(labels)  # (N,7)
    X = np.concatenate([strength_abs, strength_pos, strength_neg, onehot], axis=1).astype(np.float32)
    # scale the 3 strength features roughly to unit range for numerical stability
    s = np.maximum(np.std(X[:, :3], axis=0, keepdims=True), 1e-6)
    X[:, :3] = (X[:, :3] - np.mean(X[:, :3], axis=0, keepdims=True)) / s
    return X

def topk_abs_edges(A, keep_ratio=0.15):
    """
    Keep the top-|corr| undirected edges by a global ratio.
    Returns symmetric edge_index (2,E*2) and edge_weight (E*2,).
    """
    N = A.shape[0]
    iu = np.triu_indices(N, k=1)
    vals = A[iu]
    m = len(vals)
    k = max(1, int(round(keep_ratio * m)))
    # indices of top-k by absolute value
    idx = np.argpartition(-np.abs(vals), kth=k-1)[:k]
    i_keep = iu[0][idx]
    j_keep = iu[1][idx]
    w_keep = vals[idx]

    # make symmetric (i,j) and (j,i)
    ei = np.concatenate([i_keep, j_keep, j_keep, i_keep])
    ej = np.concatenate([j_keep, i_keep, i_keep, j_keep])
    ew = np.concatenate([w_keep, w_keep, w_keep, w_keep]).astype(np.float32)
    edge_index = np.vstack([ei, ej]).astype(np.int64)
    return edge_index, ew

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fc_dir", required=True, help=r'FC CSV folder (e.g. C:\Users\jerom\OneDrive\Desktop\UM_1\fc_results\fc)')
    ap.add_argument("--out_dir", required=True, help=r'Root output (e.g. C:\Users\jerom\OneDrive\Desktop\UM_1\fc_results)')
    ap.add_argument("--keep_ratio", type=float, default=0.15, help="Fraction of undirected edges to keep (0-1). Default=0.15")
    args = ap.parse_args()

    fc_dir = Path(args.fc_dir)
    out_root = Path(args.out_dir)
    out_npz = out_root / "graphs_npz"
    out_pyg = out_root / "graphs_pyg"
    out_npz.mkdir(parents=True, exist_ok=True)
    out_pyg.mkdir(parents=True, exist_ok=True)

    # Canonical 200-label order
    sch = datasets.fetch_atlas_schaefer_2018(n_rois=200, yeo_networks=7, resolution_mm=2)
    roi_order = list(sch.labels)[1:]  # drop 'Background'

    # Try optional PyG
    have_pyg = False
    try:
        import torch
        from torch_geometric.data import Data
        have_pyg = True
    except Exception:
        pass

    rows = []
    fc_files = sorted(fc_dir.glob("*.csv"))
    if not fc_files:
        raise SystemExit(f"No FC CSVs in {fc_dir}")

    for f in fc_files:
        sub = f.stem
        F = pd.read_csv(f, index_col=0)
        # Reindex to the canonical 200x200; fill missing with 0 (handles 199-ROI cases)
        F = F.reindex(index=roi_order, columns=roi_order)
        if F.isnull().any().any():
            F = F.fillna(0.0)

        A = 0.5 * (F.values + F.values.T)
        np.fill_diagonal(A, 0.0)

        # Node features
        X = make_node_features(A, roi_order)  # (N,10)

        # Sparse edges
        edge_index, edge_weight = topk_abs_edges(A, keep_ratio=args.keep_ratio)

        # Save neutral NPZ
        np.savez_compressed(
            out_npz / f"{sub}.npz",
            edge_index=edge_index,
            edge_weight=edge_weight,
            x=X,
            roi_order=np.array(roi_order, dtype=object),
        )

        # Optional: save PyG Data (if torch_geometric available)
        if have_pyg:
            import torch
            from torch_geometric.data import Data
            data = Data(
                x=torch.from_numpy(X),
                edge_index=torch.from_numpy(edge_index),
                edge_attr=torch.from_numpy(edge_weight).unsqueeze(1),  # (E,1)
            )
            torch.save(data, out_pyg / f"{sub}.pt")

        rows.append(
            {
                "subject": sub,
                "npz": str(out_npz / f"{sub}.npz"),
                "pyg_pt": str(out_pyg / f"{sub}.pt") if have_pyg else "",
                "N": A.shape[0],
                "E_undirected_kept": edge_index.shape[1] // 2,  # because we doubled for symmetry
            }
        )
        print(f"[OK] {sub}: N={A.shape[0]}  undirected_kept≈{edge_index.shape[1]//2}")

    pd.DataFrame(rows).to_csv(out_root / "graphs_index.csv", index=False)
    print(f"\nSaved graphs to:\n  {out_npz}\n  {out_pyg if have_pyg else '(PyG not installed -> skipped)'}")
    print(f"Index: {out_root/'graphs_index.csv'}")

if __name__ == "__main__":
    main()
