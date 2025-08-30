# train_unsup_gnn.py
# Self-supervised GNN: reconstruct edge weights, export embeddings, cluster.

import argparse, json, random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import random_split
from torch_geometric.loader import DataLoader
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from unsup_dataset import load_graph_list
from unsup_model import GraphAutoEncoder

def set_seed(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def train_epoch(model, loader, opt, device):
    model.train()
    losses = []
    for batch in loader:
        batch = batch.to(device)
        w_hat, w_true, _ = model(batch)
        loss = torch.mean((w_hat - w_true)**2)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
    return float(np.mean(losses)) if losses else 0.0

@torch.no_grad()
def embed_all(model, loader, device):
    model.eval()
    G, subs = [], []
    for batch in loader:
        batch = batch.to(device)
        _, _, g = model(batch)
        G.append(g.cpu().numpy())
        # DataLoader collates custom strings into a list
        subs.extend(batch.subject)
    return np.vstack(G), subs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs_root", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--pool_ratio", type=float, default=0.8)
    ap.add_argument("--dropout", type=float, default=0.25)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prefer_npz", action="store_true", help="Force using graphs_npz (recommended on PyTorch 2.6+)")
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load graphs (force NPZ if flag set)
    data_list, subjects = load_graph_list(Path(args.graphs_root), prefer_npz=bool(args.prefer_npz))
    for d, s in zip(data_list, subjects):
        d.subject = s

    n = len(data_list)
    n_train = int(0.9 * n)
    n_val = n - n_train
    train_set, val_set = random_split(data_list, [n_train, n_val], generator=torch.Generator().manual_seed(args.seed))
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader   = DataLoader(val_set,   batch_size=args.batch_size, shuffle=False)
    all_loader   = DataLoader(data_list, batch_size=args.batch_size, shuffle=False)

    in_dim = data_list[0].x.size(1)
    model = GraphAutoEncoder(in_dim=in_dim, hidden=args.hidden, pool_ratio=args.pool_ratio, dropout=args.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=5e-4)

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    best_val = float("inf"); best_state = None; patience, bad = 20, 0
    for epoch in range(1, args.epochs + 1):
        tr_loss = train_epoch(model, train_loader, opt, device)
        with torch.no_grad():
            model.eval()
            val_losses = []
            for batch in val_loader:
                batch = batch.to(device)
                w_hat, w_true, _ = model(batch)
                val_losses.append(torch.mean((w_hat - w_true)**2).item())
            val_loss = float(np.mean(val_losses)) if val_losses else tr_loss

        print(f"[{epoch:03d}] train_mse={tr_loss:.5f}  val_mse={val_loss:.5f}")
        if val_loss < best_val - 1e-5:
            best_val = val_loss; best_state = {k: v.cpu() for k, v in model.state_dict().items()}; bad = 0
            torch.save(best_state, out_dir / "best_autoencoder.pt")
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    Z, subs = embed_all(model, all_loader, device)  # (#subjects, hidden)

    km = KMeans(n_clusters=2, random_state=args.seed, n_init="auto").fit(Z)
    labels = km.labels_
    try:
        sil = silhouette_score(Z, labels)
    except Exception:
        sil = float("nan")

    np.save(out_dir / "graph_embeddings.npy", Z)
    with open(out_dir / "subjects.txt", "w") as f:
        for s in subs: f.write(s + "\n")
    with open(out_dir / "clusters_k2.csv", "w") as f:
        f.write("subject,cluster\n")
        for s, c in zip(subs, labels): f.write(f"{s},{c}\n")
    with open(out_dir / "summary.json", "w") as f:
        json.dump({"best_val_mse": best_val, "silhouette_k2": sil}, f, indent=2)

    print("\nSaved: best_autoencoder.pt, graph_embeddings.npy, subjects.txt, clusters_k2.csv, summary.json")

if __name__ == "__main__":
    main()
