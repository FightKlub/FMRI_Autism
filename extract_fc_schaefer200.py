# extract_fc_schaefer200.py
# Robust extraction of ROI time-series (Schaefer-200) and FC matrices from preprocessed rs-fMRI (.nii or .nii.gz)
# Works even if some parcels fall outside FoV (e.g., 199 instead of 200); labels always match columns.

import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt
from nilearn import datasets, image
from nilearn.maskers import NiftiLabelsMasker


def find_rest(root: Path):
    """Recursively find rest.nii and rest.nii.gz under data_root."""
    return sorted(root.rglob("rest.nii")) + sorted(root.rglob("rest.nii.gz"))


def robust_corr(ts: np.ndarray) -> np.ndarray:
    """Pearson correlation with symmetry + clean diagonal."""
    ts = np.nan_to_num(ts, nan=0.0)
    C = np.corrcoef(ts, rowvar=False)
    C = np.nan_to_num(C, nan=0.0, posinf=1.0, neginf=-1.0)
    C = 0.5 * (C + C.T)
    np.fill_diagonal(C, 0.0)
    return C


def heatmap(C: np.ndarray, out_png: Path):
    """Quick FC heatmap."""
    plt.figure(figsize=(5, 5), dpi=140)
    plt.imshow(C, vmin=-1, vmax=1)
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.title("FC (Pearson r)")
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()


def guess_sid(p: Path) -> str:
    """Heuristic: deepest all-digit folder name becomes subject id; else use parent folder."""
    for part in p.parts[::-1]:
        if part.isdigit():
            return part
    return p.parent.name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help=r"e.g. C:\Users\jerom\OneDrive\Desktop\UM_1\UM_1")
    ap.add_argument("--out_dir", required=True, help=r"e.g. D:\OUT_FC")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    (out_dir / "timeseries").mkdir(parents=True, exist_ok=True)
    (out_dir / "fc").mkdir(parents=True, exist_ok=True)
    (out_dir / "qc").mkdir(parents=True, exist_ok=True)

    # Fetch Schaefer-200 (7-network, 2mm). sch.labels length is 201 (index 0 is 'Background').
    sch = datasets.fetch_atlas_schaefer_2018(n_rois=200, yeo_networks=7, resolution_mm=2)
    atlas_map = sch.maps
    labels_all = list(sch.labels)  # index 0 = Background; 1..200 = parcels

    rest_files = find_rest(data_root)
    if not rest_files:
        print(f"No rest.nii or rest.nii.gz found under: {data_root}")
        sys.exit(1)

    rows = []
    for rest in rest_files:
        sid = guess_sid(rest)
        try:
            # Load functional and TR
            img = image.load_img(str(rest))
            hdr = nib.load(str(rest)).header
            tr = float(hdr.get_zooms()[3]) if len(hdr.get_zooms()) > 3 else 2.0

            # Resample atlas to functional space
            try:
                atlas_res = image.resample_to_img(
                    atlas_map, img, interpolation="nearest", force_resample=True, copy_header=True
                )
            except TypeError:
                # For older nilearn without these kwargs
                atlas_res = image.resample_to_img(atlas_map, img, interpolation="nearest")

            # Determine which parcel IDs actually exist after resampling (exclude background 0)
            lab = atlas_res.get_fdata()
            present_ids = sorted(int(x) for x in np.unique(lab) if x > 0)
            if len(present_ids) == 0:
                print(f"[SKIP] {sid}: No parcels present after resampling (check MNI alignment).")
                continue
            labels_used = [labels_all[i] for i in present_ids]  # map IDs -> human-readable names

            # Extract ROI mean time series for present parcels
            masker = NiftiLabelsMasker(
                labels_img=atlas_res,
                standardize="zscore_sample",
                detrend=True,
                low_pass=0.1,
                high_pass=0.01,
                t_r=tr,
                strategy="mean",
            )
            ts = masker.fit_transform(img)  # columns correspond to present_ids ascending
            if ts.shape[1] != len(present_ids):
                raise RuntimeError(
                    f"Timeseries columns ({ts.shape[1]}) != present parcel count ({len(present_ids)})."
                )

            # FC correlation
            C = robust_corr(ts)

            # Save CSVs with matching labels
            ts_path = out_dir / "timeseries" / f"{sid}.csv"
            fc_path = out_dir / "fc" / f"{sid}.csv"
            pd.DataFrame(ts, columns=labels_used).to_csv(ts_path, index=False)
            pd.DataFrame(C, index=labels_used, columns=labels_used).to_csv(fc_path)
            heatmap(C, out_dir / "qc" / f"{sid}_fc.png")

            rows.append(
                {
                    "subject": sid,
                    "rest_path": str(rest),
                    "T": ts.shape[0],
                    "R": ts.shape[1],
                    "ts_csv": str(ts_path),
                    "fc_csv": str(fc_path),
                }
            )
            print(f"[OK] {sid}  T={ts.shape[0]}  R={ts.shape[1]}")

        except Exception as e:
            print(f"[FAIL] {sid}: {e}")

    pd.DataFrame(rows).to_csv(out_dir / "index.csv", index=False)
    print(f"\nDone. Outputs in: {out_dir}")


if __name__ == "__main__":
    main()
