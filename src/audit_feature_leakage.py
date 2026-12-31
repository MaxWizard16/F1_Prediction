from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR/"Data"

full_df = pd.read_csv(DATA_DIR/ "master_dataset_features.csv")
audit_df = pd.read_csv(DATA_DIR/ "master_dataset_features_audit_2022.csv")
full_subset = full_df[full_df["year"] <= 2022].copy()
sort_columns = ["year", "round", "raceId", "driverId", "constructorId", "positionOrder"]
full_subset = (full_subset.sort_values(sort_columns).reset_index(drop=True))
audit_df = (audit_df.sort_values(sort_columns).reset_index(drop=True))

print("Full dataset subset:", full_subset.shape)
print("Audit dataset:", audit_df.shape)

assert len(full_subset) == len(audit_df)
assert audit_df["year"].max() == 2022

print("\nRunning temporal leakage test...")

pd.testing.assert_frame_equal(full_subset, audit_df, check_exact=False, rtol=1e-10, atol= 1e-10)

print("\nTemporal Leakage Test Passed")
print("All historical records and features match.")
print("Rows verified:", len(audit_df))
print("Columns verified:", len(audit_df.columns))