# qc_shapes.py
import pandas as pd, numpy as np

ts = pd.read_csv("ts_one_subject.csv")            # header row, no index col
fc = pd.read_csv("fc_one_subject.csv", index_col=0)  # row labels in first col

print("TS shape:", ts.shape)   # expect (300, 200) or similar
print("FC shape:", fc.shape)   # expect (200, 200)

# FC must be symmetric with ~0 diagonal
sym_err = np.abs(fc.values - fc.values.T).max()
print("FC symmetry max-abs error:", sym_err)
print("FC diag mean (should be ~0):", np.diag(fc.values).mean())

# column/row label agreement
print("labels match:", (fc.columns.tolist()==fc.index.tolist()))
