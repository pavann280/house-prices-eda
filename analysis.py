"""Run from the project folder with the Kaggle training CSV."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def analyze(path):
    data = pd.read_csv(path)
    if not data.Id.is_unique or not data.SalePrice.gt(0).all():
        raise ValueError("Expected unique IDs and positive sale prices")
    print("Rows, columns:", data.shape)
    print("Missing values by field", data.isna().sum().nlargest(8), sep="\n")
    print("Price skew before and after log1p:", data.SalePrice.skew(), np.log1p(data.SalePrice).skew())
    print(data.groupby("OverallQual").SalePrice.agg(["size", "median"]))
    print("Large, low-priced sales:", ((data.GrLivArea > 4000) & (data.SalePrice < 300000)).sum())
    numeric = ["OverallQual", "GrLivArea", "YearBuilt", "GarageCars", "TotalBsmtSF"]
    fields = numeric + ["Neighborhood"]
    if data[fields + ["YrSold", "SalePrice"]].isna().any().any():
        raise ValueError("Required fields contain missing data")
    split = data.YrSold.max()
    train, test = data[data.YrSold < split], data[data.YrSold == split].copy()
    print("Holdout year and counts:", split, len(train), len(test))
    transform = ColumnTransformer([
        ("scaled", StandardScaler(), numeric),
        ("district", OneHotEncoder(handle_unknown="ignore"), ["Neighborhood"])
    ])
    errors = {}
    for name, model in [("Median", DummyRegressor(strategy="median")),
                        ("Ridge", make_pipeline(transform, Ridge(alpha=10)))]:
        model.fit(train[fields], train.SalePrice)
        pred = model.predict(test[fields])
        print(name, "MAE", round(mean_absolute_error(test.SalePrice, pred)))
        errors[name] = np.abs(test.SalePrice.to_numpy() - pred)
    # Compare both predictions on each sampled sale, preserving their pairing.
    gain = errors["Median"] - errors["Ridge"]
    rng = np.random.default_rng(42)
    draws = rng.choice(gain, size=(5000, len(gain)), replace=True).mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    print(f"Mean saving in absolute error: ${gain.mean():,.0f} (95% interval ${low:,.0f} to ${high:,.0f})")
    print(f"Ridge closer on {(gain > 0).sum()} of {len(test)} sales, ties: {(gain == 0).sum()}")
    test["absolute_error"] = abs(test.SalePrice - pred)
    print(test.groupby("Neighborhood").absolute_error.agg(["size","mean"]).query("size >= 10").sort_values("mean", ascending=False).round())
    return data

if __name__ == "__main__":
    analyze(Path(sys.argv[1]) if len(sys.argv)>1 else Path("train.csv"))
