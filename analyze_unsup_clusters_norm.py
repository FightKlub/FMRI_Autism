# analyze_unsup_clusters_norm.py
# Robust post-hoc analysis with ID normalization (keeps only digits and compares as integers)

from pathlib import Path
import json, sys, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

try:
    import umap
    HAVE_UMAP = True
except Exception:
    HAVE_UMAP = False

from nilearn import datasets

NETS = ["Vis","SomMot","DorsAttn","SalVentAttn","Limbic","Cont","Default"]

def norm_id(s):
    """Return integer ID by stripping all non-digits. None if no digits."""
    s = str(s)
    digits = re.sub(r"\D+", "", s)
    return int(digits) if digits else None

def parse_network(label: str) -> str:
    for p in NETS:
        if f"_{p}_" in label:
            return p
    return "Default"

def heatmap(M, title, out_png, vmin=None, vmax=None, cmap="coolwarm"):
    plt.figure(figsize=(6.0, 5.8), dpi=140)
    im = plt.imshow(M, vmin=vmin, vmax=vmax, cmap=cmap)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_png); plt.close()

def main():
    root = Path(r"C:\Users\jerom\OneDrive\Desktop\UM_1\fc_results")
    out  = root / "unsup_analysis"; out.mkdir(parents=True, exist_ok=True)
    fc_dir = root / "fc"
    clusters_csv = root / "unsup_run1" / "clusters_k2.csv"
    summary_json = root / "unsup_run1" / "summary.json"
    emb_npy = root / "unsup_run1" / "graph_embeddings.npy"
    subs_txt = root / "unsup_run1" / "subjects.txt"

    # Canonical Schaefer order
    sch = datasets.fetch_atlas_schaefer_2018(n_rois=200, yeo_networks=7, resolution_mm=2)
    roi_order = list(sch.labels)[1:]
    n = len(roi_order)

    # ---- Load clusters & normalize IDs ----
    cl = pd.read_csv(clusters_csv)
    cl["subject_norm"] = cl["subject"].map(norm_id)
    cl = cl.dropna(subset=["subject_norm"]).astype({"subject_norm": int})
    counts = cl["cluster"].value_counts().to_dict()
    print("Cluster sizes (raw):", counts)

    sil = np.nan
    if summary_json.exists():
        with open(summary_json, "r") as f:
            sil = json.load(f).get("silhouette_k2", np.nan)
    print(f"Silhouette (k=2): {sil:.3f}")

    # ---- Load embeddings & normalize IDs ----
    emb_ok = False
    if Path(emb_npy).exists() and Path(subs_txt).exists():
        Z = np.load(emb_npy)     # (#subjects, hidden)
        subs = [s.strip() for s in Path(subs_txt).read_text().splitlines() if s.strip() != ""]
        ids_emb = [norm_id(s) for s in subs]
        # build index maps
        emb_index = {}
        for i, sid in enumerate(ids_emb):
            if sid is not None and sid not in emb_index:  # first occurrence
                emb_index[sid] = i

        S_emb = set(emb_index.keys())
        S_clu = set(cl["subject_norm"].tolist())
        inter = sorted(S_emb.intersection(S_clu))
        Path(out / "only_in_clusters.txt").write_text("\n".join(map(str, sorted(S_clu - S_emb))))
        Path(out / "only_in_embeddings.txt").write_text("\n".join(map(str, sorted(S_emb - S_clu))))
        print(f"Embeddings: {len(S_emb)}  Clusters: {len(S_clu)}  Intersection: {len(inter)}")

        if len(inter) > 1:
            rows = [emb_index[sid] for sid in inter]
            X = Z[rows, :]
            y = cl.set_index("subject_norm").loc[inter, "cluster"].to_numpy()

            if HAVE_UMAP:
                reducer = umap.UMAP(n_neighbors=10, min_dist=0.25, random_state=42)
                Z2 = reducer.fit_transform(X); method = "UMAP"
            else:
                Z2 = PCA(n_components=2, random_state=42).fit_transform(X); method = "PCA"

            plt.figure(figsize=(6,5), dpi=140)
            for k in sorted(np.unique(y)):
                m = (y == k)
                plt.scatter(Z2[m,0], Z2[m,1], s=22, alpha=0.85, label=f"Cluster {k}")
            plt.legend()
            plt.title(f"Graph embeddings ({method}) — {len(inter)} subjects")
            plt.tight_layout()
            plt.savefig(out / "embeddings_2d.png"); plt.close()
            print("Saved:", out / "embeddings_2d.png")
            emb_ok = True
        else:
            print("Skipping embeddings plot (no >1 intersection after normalization).")
    else:
        print("Embeddings files not found; skipping 2D plot.")

    # ---- Load FC matrices, align by normalized IDs ----
    # Map fc file -> normalized int id
    fc_files = sorted(fc_dir.glob("*.csv"))
    id_to_fc = {}
    for f in fc_files:
        sid = norm_id(f.stem)
        if sid is not None and sid not in id_to_fc:
            id_to_fc[sid] = f
    S_fc = set(id_to_fc.keys())
    S_clu = set(cl["subject_norm"].tolist())
    inter_fc = sorted(S_fc.intersection(S_clu))
    Path(out / "only_in_fc.txt").write_text("\n".join(map(str, sorted(S_fc - S_clu))))
    print(f"FC files: {len(S_fc)}  Intersection with clusters: {len(inter_fc)}")
    if len(inter_fc) == 0:
        print("No FC files aligned with clusters after normalization.", file=sys.stderr)
        sys.exit(1)

    # Split by cluster
    subj_to_cluster = dict(zip(cl["subject_norm"], cl["cluster"]))
    F0, F1 = [], []
    for sid in inter_fc:
        f = id_to_fc[sid]
        F = pd.read_csv(f, index_col=0).reindex(index=roi_order, columns=roi_order).fillna(0.0)
        A = 0.5 * (F.values + F.values.T)
        np.fill_diagonal(A, 0.0)
        (F1 if subj_to_cluster[sid]==1 else F0).append(A)

    F0, F1 = np.stack(F0, axis=0), np.stack(F1, axis=0)
    print("Loaded FC shapes:", F0.shape, F1.shape)

    # Means and difference
    M0, M1 = F0.mean(axis=0), F1.mean(axis=0)
    np.fill_diagonal(M0, 0.0); np.fill_diagonal(M1, 0.0)
    D = M1 - M0

    pd.DataFrame(M0, index=roi_order, columns=roi_order).to_csv(out/"mean_FC_cluster0.csv")
    pd.DataFrame(M1, index=roi_order, columns=roi_order).to_csv(out/"mean_FC_cluster1.csv")
    pd.DataFrame(D,  index=roi_order, columns=roi_order).to_csv(out/"diff_FC_cluster1_minus_0.csv")
    vmax = 0.6
    heatmap(M0, "Mean FC (Cluster 0)", out/"mean_FC_c0.png", vmin=-vmax, vmax=vmax)
    heatmap(M1, "Mean FC (Cluster 1)", out/"mean_FC_c1.png", vmin=-vmax, vmax=vmax)
    heatmap(D,  "FC Difference (C1 - C0)", out/"diff_FC_c1_minus_c0.png", vmin=-0.3, vmax=0.3)
    print("Saved FC heatmaps to:", out)

    # Yeo-7 block differences
    roi_net = [parse_network(lbl) for lbl in roi_order]
    net_to_idx = {n:i for i,n in enumerate(NETS)}
    G = np.zeros((7,7), dtype=np.float64); Cnt = np.zeros((7,7), dtype=np.int64)
    iu = np.triu_indices(len(roi_order), k=1)
    for i, j in zip(*iu):
        a, b = net_to_idx[roi_net[i]], net_to_idx[roi_net[j]]
        G[a,b] += D[i,j]; G[b,a] += D[i,j]
        Cnt[a,b] += 1;    Cnt[b,a] += 1
    Gm = G / np.maximum(Cnt, 1)
    pd.DataFrame(Gm, index=NETS, columns=NETS).to_csv(out/"yeo7_diff_matrix.csv")
    heatmap(Gm, "Yeo-7 mean Δr (C1 - C0)", out/"yeo7_diff_matrix.png", vmin=-0.05, vmax=0.05)
    print("Saved Yeo-7 diff matrix.")

    # Top-50 edges by |Δr| with Cohen's d
    tri_u = np.triu_indices(len(roi_order), k=1)
    X0 = F0[:, tri_u[0], tri_u[1]]
    X1 = F1[:, tri_u[0], tri_u[1]]
    mu0, mu1 = X0.mean(axis=0), X1.mean(axis=0)
    dmu = mu1 - mu0
    s0, s1 = X0.std(axis=0, ddof=1) + 1e-8, X1.std(axis=0, ddof=1) + 1e-8
    n0, n1 = X0.shape[0], X1.shape[0]
    sp = np.sqrt(((n0-1)*s0**2 + (n1-1)*s1**2) / max(n0+n1-2, 1))
    cohend = dmu / (sp + 1e-8)

    pairs = [(roi_order[i], roi_order[j]) for i,j in zip(*tri_u)]
    nets_pair = [(parse_network(a), parse_network(b)) for a,b in pairs]
    order = np.argsort(-np.abs(dmu))[:50]
    rows = []
    for k in order:
        a,b = pairs[k]; na, nb = nets_pair[k]
        rows.append({
            "roi_i": a, "roi_j": b, "net_i": na, "net_j": nb,
            "mean_C0": float(mu0[k]), "mean_C1": float(mu1[k]),
            "delta_r": float(dmu[k]),
            "cohen_d": float(cohend[k]),
        })
    pd.DataFrame(rows).to_csv(out/"top50_edges_by_abs_diff.csv", index=False)
    print("Saved:", out/"top50_edges_by_abs_diff.csv")

    if not emb_ok:
        print("Note: embeddings plot may be skipped; check unsup_analysis/only_in_*.txt for ID mismatches.")

if __name__ == "__main__":
    main()
