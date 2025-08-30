from nilearn import datasets, image
from nilearn.maskers import NiftiLabelsMasker
import nibabel as nib, numpy as np, pandas as pd
from pathlib import Path

rest = Path(r"C:\Users\jerom\OneDrive\Desktop\UM_1\UM_1\0050272\session_1\rest_1\rest.nii.gz")  # <- adjust
img = image.load_img(str(rest))
hdr = nib.load(str(rest)).header
tr = float(hdr.get_zooms()[3]) if len(hdr.get_zooms()) > 3 else 2.0

# Fetch Schaefer-200 (7 networks), then resample to this subject's functional space
sch = datasets.fetch_atlas_schaefer_2018(n_rois=200, yeo_networks=7, resolution_mm=2)
atlas_res = image.resample_to_img(sch.maps, img, interpolation="nearest")  # (cortical only)

# Figure out which label IDs are actually present after resampling
lab = atlas_res.get_fdata()
present_ids = sorted(int(x) for x in np.unique(lab) if x > 0)  # drop background 0
labels_all = list(sch.labels)  # length 201 with background at index 0
labels_used = [labels_all[i] for i in present_ids]  # map label IDs -> names

# Extract ROI time-series only for present labels
masker = NiftiLabelsMasker(
    labels_img=atlas_res,
    standardize="zscore_sample",
    detrend=True,
    low_pass=0.1, high_pass=0.01, t_r=tr,
    strategy="mean",
)
ts = masker.fit_transform(img)           # columns correspond to present_ids in ascending order
# Safety check: make sure counts match
assert ts.shape[1] == len(present_ids), f"TS cols {ts.shape[1]} != labels {len(present_ids)}"

print("Timepoints x ROIs:", ts.shape)     # e.g., (300, 199)
C = np.corrcoef(ts, rowvar=False)
C = np.nan_to_num(C); np.fill_diagonal(C, 0.0); C = 0.5*(C + C.T)

pd.DataFrame(ts, columns=labels_used).to_csv("ts_one_subject.csv", index=False)
pd.DataFrame(C, index=labels_used, columns=labels_used).to_csv("fc_one_subject.csv")
print("Saved ts_one_subject.csv and fc_one_subject.csv")
