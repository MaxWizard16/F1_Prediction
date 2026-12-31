import pandas as pd
import numpy as np
import argparse
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--audit-cutoff-year", type=int, default=None)
args = parser.parse_args()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR/"Data"
df = pd.read_csv(DATA_DIR/"master_dataset.csv")
df = df.sort_values(["year","round", "raceId"]).reset_index(drop=True)
if args.audit_cutoff_year is not None:
    df = df[df["year"] <= args.audit_cutoff_year].copy()

source_row_count = len(df)

race_order = (df[["raceId", "year", "round"]].drop_duplicates().reset_index(drop=True))

print(race_order.head(15))
print(race_order.tail(15))
print("Unique races:", len(race_order))

constructor_races = (df.groupby(["year", "round", "raceId", "constructorId", "circuitId", "track_type"], as_index=False).agg(constructor_avg_finish=("positionOrder","mean")).sort_values(["year", "round", "raceId"]).reset_index(drop=True))
driver_races = (df.groupby(["year", "round", "raceId", "driverId", "circuitId", "track_type"], as_index=False).agg(driver_avg_finish = ("positionOrder", "mean"), driver_avg_quali = ("qualifying_position", "mean"), driver_race_dnf = ("is_dnf", "min")).sort_values(["year", "round", "raceId"]).reset_index(drop=True))

print(constructor_races.head(20))
print("Original Rows:", len(df))
print("Constructor-race rows:", len(constructor_races))
print("Duplicate constructor-race pairs:", constructor_races.duplicated(subset=["raceId", "constructorId"]).sum())
print("\nDriver-race aggregation:")
print("Original Rows:", len(df))
print("Driver-race rows:", len(driver_races))
print("Duplicate driver-race pairs:", driver_races.duplicated(subset=["raceId", "driverId"]).sum())
print(driver_races[driver_races["driverId"] == 529].head(10))
# status = pd.read_csv(DATA_DIR/"status.csv")
# df = df.merge(status[["statusId","status"]],on="statusId",how="left")
# df["is_dnf"] = (~df["status"].str.contains("Finished|\\+",case=False,na=False)).astype(int)

weights = np.array([0.1,0.1,0.15,0.25,0.4])
def weighted_average(x):
    # x = np.asarray(x)
    # current_weights = weights[-len(x):]
    # current_weights = current_weights / current_weights.sum()
    # return np.sum(x*current_weights)
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]

    if len(x) == 0:
        return np.nan

    current_weights = weights[-len(x):]
    current_weights = current_weights/current_weights.sum()

    return np.sum(x*current_weights)

driver_positions = driver_races.groupby("driverId")["driver_avg_finish"]
driver_races["driver_recent_form"] = (driver_positions.transform(lambda x: x.shift(1).rolling(5, min_periods =1).apply(weighted_average, raw=True)))
driver_races["driver_recent_3"] =(driver_positions.transform(lambda x: x.shift(1).rolling(3, min_periods=1).mean()))
driver_races["driver_recent_10"] =(driver_positions.transform(lambda x: x.shift(1).rolling(10, min_periods=1).mean()))
driver_races["driver_recent_momentum"] = (driver_races["driver_recent_10"] - driver_races["driver_recent_3"])
driver_races["driver_tracktype_form"] = (driver_races.groupby(["driverId", "track_type"])["driver_avg_finish"].transform(lambda x: x.shift(1).expanding().mean()))
driver_races["driver_circuit_form"] = (driver_races.groupby(["driverId", "circuitId"])["driver_avg_finish"].transform(lambda x: x.shift(1).expanding().mean()))
driver_races["driver_dnf_rate"] = (driver_races.groupby("driverId")["driver_race_dnf"].transform(lambda x: x.shift(1).expanding().mean()))
driver_races["driver_recent_qualifying_form"] = (driver_races.groupby("driverId")["driver_avg_quali"].transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean()))
driver_features = ["driver_recent_form", "driver_recent_3", "driver_recent_10", "driver_recent_momentum", "driver_tracktype_form", "driver_circuit_form", "driver_dnf_rate", "driver_recent_qualifying_form"]
original_row_count = len(df)
df = df.merge(driver_races[["raceId", "driverId"] + driver_features], on=["raceId", "driverId"], how="left",validate="many_to_one")
assert len(df) == original_row_count

print("\nDriver feature consistencty:")
print(df.groupby(["raceId", "driverId"])[driver_features].nunique(dropna=False).max())
print(driver_races.loc[driver_races["driverId"] == 529, ["year", "round", "driver_avg_finish", "driver_recent_form", "driver_recent_3"]].head(10))



constructor_races["constructor_recent_form"] = (constructor_races.groupby("constructorId")["constructor_avg_finish"].transform(lambda x: x.shift(1).rolling(5, min_periods=1).apply(weighted_average, raw=False)))
constructor_races["constructor_recent_3"] = (constructor_races.groupby("constructorId")["constructor_avg_finish"].transform(lambda x: x.shift(1).rolling(3, min_periods=1).mean()))
constructor_races["constructor_recent_10"] = (constructor_races.groupby("constructorId")["constructor_avg_finish"].transform(lambda x: x.shift(1).rolling(10, min_periods=1).mean()))
constructor_races["constructor_recent_momentum"] = (constructor_races["constructor_recent_10"] - constructor_races["constructor_recent_3"])
constructor_races["constructor_circuit_form"] = (constructor_races.groupby(["constructorId", "circuitId"])["constructor_avg_finish"].transform(lambda x: x.shift(1).expanding().mean()))
constructor_races["constructor_tracktype_form"] = (constructor_races.groupby(["constructorId", "track_type"])["constructor_avg_finish"].transform(lambda x: x.shift(1).expanding().mean()))
constructor_features = ["constructor_recent_form", "constructor_recent_3", "constructor_recent_10", "constructor_recent_momentum", "constructor_circuit_form", "constructor_tracktype_form"]
df = df.merge(constructor_races[["raceId", "constructorId"] + constructor_features], on=["raceId", "constructorId"], how="left", validate="many_to_one")
assert len(df) == source_row_count

print(constructor_races.loc[constructor_races["constructorId"] == 51, ["year", "round", "constructor_avg_finish", "constructor_recent_form", "constructor_recent_3"]].head(10))
print("Constructor feature consistency:")
print(df.groupby(["raceId", "constructorId"])[constructor_features].nunique(dropna=False).max())




# df["driver_recent_form"] = (df.groupby("driverId")["positionOrder"].transform(lambda x: x.shift(1).rolling(5,min_periods=1).apply(weighted_average,raw=False)))
# print(df[["driverId","raceId","positionOrder","driver_recent_form"]].head(20))
# df["constructor_recent_form"] = (df.groupby("constructorId")["positionOrder"].transform(lambda x:x.shift(1).rolling(5,min_periods=1).apply(weighted_average,raw=False)))
# driver_1 = df[df["driverId"] == 1]
# print(driver_1[["raceId","positionOrder","driver_recent_form"]].head(15))
# df["driver_recent_3"] = (
#     df.groupby("driverId")["positionOrder"].transform(
#         lambda x: x.shift(1).rolling(3,min_periods=1).mean()
#     )
# )

# df["driver_recent_10"] = (
#     df.groupby("driverId")["positionOrder"].transform(
#         lambda x: x.shift(1).rolling(10,min_periods=1).mean()
#     )
# )

# df["driver_recent_momentum"] = (
#     df["driver_recent_10"] - df["driver_recent_3"]
# )

# df["constructor_recent_3"] = (
#     df.groupby("constructorId")["positionOrder"].transform(
#         lambda x: x.shift(1).rolling(3,min_periods=1).mean()
#     )
# )


# df["constructor_recent_10"] = (
#     df.groupby("constructorId")["positionOrder"].transform(
#         lambda x: x.shift(1).rolling(10,min_periods=1).mean()
#     )
# )

# df["constructor_recent_momentum"] = (
#     df["constructor_recent_10"] - df["constructor_recent_3"]
# )

# df["driver_tracktype_form"] = (
#     df.groupby(
#         [
#             "driverId","track_type"
#         ]
#     )["positionOrder"].transform(
#         lambda x: x.shift(1).expanding().mean()
#     )
# )

# df["constructor_tracktype_form"] = (
#     df.groupby(
#         [
#             "constructorId","track_type"
#         ]
#     )["positionOrder"].transform(
#         lambda x: x.shift(1).expanding().mean()
#     )
# )

df["relative_grid"] = (
    df["grid"]/df.groupby("raceId")["grid"].transform("max")
)

# df["team_average_form"] = (
#     df.groupby(
#         ["raceId","constructorId"]
#     )["driver_recent_form"].transform("mean")
# )

# df["driver_vs_teammate"] = (
#     df["driver_recent_form"] - df["team_average_form"]
# )
df["team_average_form"] = (df.groupby(["raceId", "constructorId"])["driver_recent_form"].transform("mean"))
df["driver_vs_teammate"] = (df["driver_recent_form"] - df["team_average_form"])

df["relative_grid"] = (df["relative_grid"].fillna(0.5))

# df["driver_circuit_form"] = (df.groupby(["driverId","circuitId"])["positionOrder"].transform(lambda x: x.shift(1).expanding().mean()))
# df["constructor_circuit_form"] = (df.groupby(["constructorId","circuitId"])["positionOrder"].transform(lambda x: x.shift(1).expanding().mean()))

# df["driver_dnf_rate"] = (df.groupby("driverId")["is_dnf"].transform(lambda x: x.shift(1).expanding().mean()))
df["driver_dnf_rate"] = df["driver_dnf_rate"].fillna(0)



# df["driver_recent_qualifying_form"] = (df.groupby("driverId")["qualifying_position"].transform(lambda x:x.shift(1).rolling(5,min_periods=1).mean()))

race_statistics = (df.groupby(["year", "round", "raceId"], as_index=False).agg(finish_sum =("positionOrder", "sum"), finish_count = ("positionOrder", "count"), quali_sum = ("qualifying_position", "sum"), quali_count = ("qualifying_position", "count")).sort_values(["year","round","raceId"]).reset_index(drop=True))
race_statistics["historical_avg_finish"] = (race_statistics["finish_sum"].cumsum().shift(1)/race_statistics["finish_count"].cumsum().shift(1))
race_statistics["historical_avg_quali"] = (race_statistics["quali_sum"].cumsum().shift(1)/race_statistics["quali_count"].cumsum().shift(1))
race_statistics["historical_avg_finish"] = (race_statistics["historical_avg_finish"].fillna(10.5))
race_statistics["historical_avg_quali"] = (race_statistics["historical_avg_quali"].fillna(10.5))

# overall_average_finish = df["positionOrder"].mean()
# overall_average_qualification = df["qualifying_position"].mean()
race_lookup = race_statistics.set_index("raceId")
overall_average_finish = df["raceId"].map(race_lookup["historical_avg_finish"])
overall_average_qualification = df["raceId"].map(race_lookup["historical_avg_quali"])
df["driver_recent_3"] = (
    df["driver_recent_3"].fillna(overall_average_finish)
)

df["driver_recent_10"] = (
    df["driver_recent_10"].fillna(overall_average_finish)
)

df["constructor_recent_3"] = (
    df["constructor_recent_3"].fillna(overall_average_finish)
)

df["constructor_recent_10"] = (
    df["constructor_recent_10"].fillna(overall_average_finish)
)

df["driver_recent_momentum"] = (
    df["driver_recent_momentum"].fillna(0)
)

df["constructor_recent_momentum"] = (
    df["constructor_recent_momentum"].fillna(0)
)

df["driver_tracktype_form"] = (
    df["driver_tracktype_form"].fillna(overall_average_finish)
)

df["constructor_tracktype_form"] = (
    df["constructor_tracktype_form"].fillna(overall_average_finish)
)

# df["driver_vs_teammate"] = (
#     df["driver_vs_teammate"].fillna(0)
# )

df["driver_recent_form"] = (df["driver_recent_form"].fillna(overall_average_finish))
df["constructor_recent_form"] = (df["constructor_recent_form"].fillna(overall_average_finish))
df["driver_circuit_form"] = (df["driver_circuit_form"].fillna(overall_average_finish))
df["driver_recent_qualifying_form"] = (df["driver_recent_qualifying_form"].fillna(overall_average_qualification))
df["constructor_circuit_form"] = (df["constructor_circuit_form"]).fillna(overall_average_finish)
df["team_average_form"] = (df.groupby(["raceId", "constructorId"])["driver_recent_form"].transform("mean"))
df["driver_vs_teammate"] = (df["driver_recent_form"] - df["team_average_form"])

assert df["team_average_form"].notna().all()
assert df["driver_vs_teammate"].notna().all()

print("\nHistorical fallback averages:")
print(race_statistics[["year", "round", "historical_avg_finish", "historical_avg_quali"]].head(10))
print("\nRemaining missing values:")
print(df.isna().sum())

duplicate_driver_races = df.duplicated(subset=["raceId", "driverId"], keep=False)

print("\nDriver-race audit:")
print("Rows involved in duplicate driver-race pairs:", duplicate_driver_races.sum())

if duplicate_driver_races.any():
    print(df.loc[duplicate_driver_races, ["raceId", "year", "round", "driverId", "constructorId", "positionOrder"]].head(20))

print("\nGrid position audit:")
print("Minimum grid:", df["grid"].min())
print("Maximum grid:", df["grid"].max())
print("Zero grid entries:", (df["grid"] == 0).sum())

# df.to_csv(DATA_DIR/"master_dataset_features.csv",index = False)
if args.audit_cutoff_year is None:
    output_file = DATA_DIR / "master_dataset_features.csv"

else:
    output_file = DATA_DIR / (f"master_dataset_features_audit_"f"{args.audit_cutoff_year}.csv")
df.to_csv(output_file, index= False)
print("\nSaved:", output_file)