import joblib
import os
from pathlib import Path
import pandas as pd
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.base import clone
import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import (
    LinearRegression, Ridge, Lasso, ElasticNet
)

from sklearn.ensemble import(
    RandomForestRegressor,ExtraTreesRegressor,GradientBoostingRegressor,AdaBoostRegressor,HistGradientBoostingRegressor
)

from sklearn.tree import DecisionTreeRegressor
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR/"Data"
GRAPH_DIR = BASE_DIR/ "graphs"
GRAPH_DIR.mkdir(exist_ok=True)
MODEL_DIR  = BASE_DIR/ "Models"
MODEL_DIR.mkdir(exist_ok=True)
df = pd.read_csv(DATA_DIR/ "master_dataset_features.csv")
print(df.columns.tolist())

train_df = df[df["year"]<=2022]
test_df = df[df["year"]>=2023]

unique_races = train_df["raceId"].unique()

print("Training rows:", len(train_df))
print("Unique Training Races:", len(unique_races))
print("First 10 races:", unique_races[:10])

tscv = TimeSeriesSplit(n_splits=5)

for fold, (train_idx, val_idx) in enumerate(tscv.split(unique_races), start=1):
    print(f"\nFold {fold}")

    train_races = unique_races[train_idx]
    val_races = unique_races[val_idx]

    # print("Training races:", len(train_races))
    # print("Validation races:", len(val_races))

    fold_train = train_df[train_df["raceId"].isin(train_races)]
    fold_val = train_df[train_df["raceId"].isin(val_races)]

    assert set(train_races).isdisjoint(set(val_races))

    print("Training rows:", len(fold_train))
    print("Validation rows:", len(fold_val))
    print("Training years:", fold_train["year"].min(), "-" , fold_train["year"].max())
    print("Validation years:", fold_val["year"].min(),"-",fold_val["year"].max())

# exit()
features = [
    "driverId","constructorId","circuitId","year","grid","driver_recent_form","constructor_recent_form","driver_recent_qualifying_form","driver_circuit_form","constructor_circuit_form","driver_dnf_rate","driver_recent_3","driver_recent_10","driver_recent_momentum","constructor_recent_3","constructor_recent_10","constructor_recent_momentum","driver_tracktype_form","constructor_tracktype_form","relative_grid","driver_vs_teammate"
]

X_train = train_df[features]
y_train = train_df["positionOrder"]

X_test = test_df[features]
y_test = test_df["positionOrder"]

categorical_cols= [
    "driverId","constructorId","circuitId"
]
numerical_cols = [feature for feature in features if feature not in categorical_cols]

numeric_transformer = Pipeline(steps=[("scaler", StandardScaler())])
categorical_transformer = Pipeline(steps=[("onehot", OneHotEncoder(handle_unknown="ignore"))])

preprocessor = ColumnTransformer(transformers=[("num", numeric_transformer, numerical_cols), ("cat", categorical_transformer, categorical_cols)])

models = {
    "CatBoost": CatBoostRegressor(
        iterations=3000, learning_rate=0.02, depth=8, verbose=0,loss_function="MAE"
    ),

    "LightGBM": Pipeline(steps=[("preprocessor", clone(preprocessor)),("regressor",LGBMRegressor(
        n_estimators=3000, learning_rate=0.02,num_leaves=63,max_depth=-1,subsample=0.8,colsample_bytree=0.8,random_state=42,force_col_wise=True))]
    ),

    "XGBoost": Pipeline(steps=[("preprocessor", clone(preprocessor)),("regressor",XGBRegressor(
        n_estimators=3000, learning_rate=0.02, max_depth = 8,subsample = 0.8, colsample_bytree = 0.8, objective = "reg:squarederror", random_state=42,n_jobs=-1
    ))]),

    "RandomForest": Pipeline(steps=[("preprocessor", clone(preprocessor)),("regressor",RandomForestRegressor(
        n_estimators=500,n_jobs=-1,random_state=42))]
    ),

    "ExtraTrees": Pipeline(steps=[("preprocessor", clone(preprocessor)),("regressor",ExtraTreesRegressor(
        n_estimators=1500,min_samples_leaf=2, n_jobs=-1, random_state=42))]
    ),

    "GradientBoosting": Pipeline(steps=[("preprocessor", clone(preprocessor)),("regressor",GradientBoostingRegressor(
        n_estimators=500,learning_rate=0.05))]
    ),

    "AdaBoost": Pipeline(steps=[("preprocessor", clone(preprocessor)),("regressor",AdaBoostRegressor(
        n_estimators=500,learning_rate=0.05,random_state=42))]
    ),

    "DecisionTree": Pipeline(steps=[("preprocessor", clone(preprocessor)),("regressor",DecisionTreeRegressor(
        random_state=42))]
    ),
    
    "Ridge": Pipeline(steps=[("preprocessor", preprocessor), ("regressor", Ridge())]),

    "LinearRegression": Pipeline(steps=[("preprocessor", clone(preprocessor)),("regressor",LinearRegression())]),

    # "HistGradientBoosting": HistGradientBoostingRegressor(
    #     learning_rate=0.02,max_depth=8,max_iter=1500,random_state=42
    # ),

    "Lasso" : Pipeline(steps=[("preprocessor", clone(preprocessor)),("regressor",Lasso())]),

    "ElasticNet" : Pipeline(steps=[("preprocessor", clone(preprocessor)),("regressor",ElasticNet())])
}



# X_train_encoded = pd.get_dummies(
#     X_train,columns=categorical_cols
# )

# X_test_encoded = pd.get_dummies(
#     X_test,columns=categorical_cols
# )

# X_train_encoded,X_test_encoded = (
#     X_train_encoded.align(
#         X_test_encoded,join="left",axis=1,fill_value=0
#     )
# )

results = []
trained_models = {}



for name,model in models.items():
    print(f"\nTraining {name}")
    if name == "CatBoost":
        model.fit(
            X_train,y_train,cat_features=categorical_cols
        )
        predictions = model.predict(X_test)
        
    else:
        model.fit(
            X_train,y_train
        )
        predictions = model.predict(X_test)
    trained_models[name] = model
    mae = mean_absolute_error(
        y_test,predictions
    )

    results.append({
        "Model":name, "MAE" : mae
    })
    print(
        f"{name} MAE = {mae: .4f}"
    )

results_df = pd.DataFrame(results)
results_df = (
    results_df.sort_values("MAE")
)

test_model = clone(models["Ridge"])
test_model.fit(X_train, y_train)
test_predictions = test_model.predict(X_test)

print("\nPipeline test successful!")
print("First 10 predictions:", test_predictions[:10])

plt.figure(figsize=(12,7))
sns.barplot(data=results_df, x ="MAE", y = "Model", hue = "Model", palette = "viridis", legend = False)
plt.title("Model Performance Comparison", fontsize = 16)
plt.xlabel("Mean Absolute Error(MAE)")
plt.ylabel("Machine Learning Model")
plt.grid(axis = "x", alpha =0.3)
plt.tight_layout()
plt.savefig(GRAPH_DIR / "model_comparison.png", dpi=300)
plt.show()

print("\nFinal Ranking")
print(results_df)
results_df.to_csv(
    DATA_DIR/"model_comparison.csv",index=False
)

plt.figure(figsize=(13, 8))
plot_df = results_df.sort_values("MAE")

ax = sns.barplot(data=plot_df, x="MAE", y= "Model", hue="Model", palette="viridis", legend= False)
for container in ax.containers:
    ax.bar_label(container, fmt="%.3f", padding=5, fontsize=10)

plt.title("F1 Race Prediction - Model Performance Comparison", fontsize = 16, fontweight = "bold", pad = 20)
plt.xlabel("Mean Absolute Error(MAE)", fontsize = 12)
plt.ylabel("Machine Learning Models", fontsize = 12)
plt.xlim(0, plot_df["MAE"].max()*1.18)
plt.grid(axis="x", linestyle="--", alpha=0.3)
plt.tight_layout()
plt.savefig(GRAPH_DIR / "model_mae_comparison.png", dpi=300, bbox_inches = "tight")
plt.show()
print("Model comparison graph saved succesfully!")

best_model_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_model_name]

print(f"Best Model : {best_model_name}")
print(f"Best MAE: {results_df.iloc[0]['MAE']:.4f}")

joblib.dump(best_model, MODEL_DIR / "best_model.pkl")
joblib.dump(features, MODEL_DIR/ "feature_columns.pkl")
# joblib.dump(list(X_train_encoded.columns), MODEL_DIR / "encoded_columns.pkl")

with open(MODEL_DIR / "model_name.txt", "w") as f:
    f.write(best_model_name)

print("\nSaved Successfully!")
print(f"Model : {MODEL_DIR/ 'best_model.pkl'}")
print(f"Features : {MODEL_DIR/ 'feature_columns.pkl'}")
print(f"Model Name : {MODEL_DIR/ 'model_name.txt'}")

print("ENSEMBLE TEST")
et_pred = trained_models["ExtraTrees"].predict(X_test)
xgb_pred = trained_models["XGBoost"].predict(X_test)
lgb_pred = trained_models["LightGBM"].predict(X_test)
ensemble_pred = (
    0.4*et_pred + 0.3*xgb_pred + 0.3*lgb_pred
)
ensemble_mae = mean_absolute_error(y_test,ensemble_pred)
print(
    f"Ensemble MAE = {ensemble_mae:.4f}"
)