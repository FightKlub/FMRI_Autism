# npz_to_pyg.py
import argparse
from pathlib import Path
import numpy as np
import torch
from torch_geometric.data import Data

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz_dir", required=True, help=r'...fc_results\graphs_npz')
    ap.add_argument("--out_dir", required=True, help=r'...fc_results\graphs_pyg')
    args = ap.parse_args()

    npz_dir = Path(args.npz_dir)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(npz_dir.glob("*.npz"))
    if not files:
        raise SystemExit(f"No .npz found in {npz_dir}")

    for f in files:
        arr = np.load(f, allow_pickle=True)
        x = torch.from_numpy(arr["x"])                               # (N, F)
        edge_index = torch.from_numpy(arr["edge_index"])             # (2, E*2)
        edge_attr = torch.from_numpy(arr["edge_weight"]).unsqueeze(1)  # (E*2, 1)
        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
        torch.save(data, out_dir / f"{f.stem}.pt")
        print(f"[OK] {f.stem}")

    print(f"Saved {len(files)} PyG graphs to: {out_dir}")

if __name__ == "__main__":
    main()
