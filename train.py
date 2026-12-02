"""
STEP 1-4: Load data -> clean -> train models -> compare -> save best model.
Run:  python train.py
Needs: train.csv (Kaggle "Food Delivery Dataset") in the same folder.
"""
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------- 1. LOAD DATA ----------
df = pd.read_csv("train.csv")
print("Rows loaded:", len(df))

# ---------- 2. CLEAN DATA ----------
# Column values have extra spaces / text, e.g. "(min) 24" and "conditions Sunny"
df = df.replace("NaN ", np.nan)
df["Time_taken(min)"] = df["Time_taken(min)"].astype(str).str.extract(r"(\d+)").astype(float)
df["Weather"] = df["Weatherconditions"].astype(str).str.replace("conditions ", "", regex=False).str.strip()
df["Traffic"] = df["Road_traffic_density"].astype(str).str.strip()

# Distance between restaurant and customer (haversine formula, in km)
def haversine(lat1, lon1, lat2, lon2):
    r = 6371
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))

df["Distance_km"] = haversine(
    df["Restaurant_latitude"].abs(), df["Restaurant_longitude"].abs(),
    df["Delivery_location_latitude"].abs(), df["Delivery_location_longitude"].abs(),
)

# Hour of the day the order was placed (e.g. "11:30:00" -> 11)
df["Order_hour"] = pd.to_datetime(df["Time_Orderd"], format="%H:%M:%S", errors="coerce").dt.hour

# Keep only the columns we need, drop rows with missing values
features = ["Distance_km", "Traffic", "Weather", "Order_hour"]
target = "Time_taken(min)"
df = df[features + [target]].replace("nan", np.nan).dropna()
print("Rows after cleaning:", len(df))

X = df[features]
y = df[target]

# ---------- 3. TRAIN MODELS ----------
# Text columns (Traffic, Weather) are converted to numbers with one-hot encoding
prep = ColumnTransformer(
    [("cat", OneHotEncoder(handle_unknown="ignore"), ["Traffic", "Weather"])],
    remainder="passthrough",
)

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
}

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ---------- 4. COMPARE ----------
results, fitted = [], {}
for name, model in models.items():
    pipe = Pipeline([("prep", prep), ("model", model)])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    results.append({
        "Model": name,
        "MAE (min)": round(mean_absolute_error(y_test, pred), 2),
        "RMSE (min)": round(float(np.sqrt(mean_squared_error(y_test, pred))), 2),
        "R2": round(r2_score(y_test, pred), 3),
    })
    fitted[name] = pipe

res = pd.DataFrame(results).sort_values("R2", ascending=False)
print("\n=== MODEL COMPARISON (use this table in your paper) ===")
print(res.to_string(index=False))
res.to_csv("results.csv", index=False)

# ---------- 5. SAVE BEST MODEL ----------
best_name = res.iloc[0]["Model"]
joblib.dump(fitted[best_name], "best_model.pkl")
print(f"\nBest model: {best_name}  -> saved as best_model.pkl")

# Save the option lists so the app can show them in dropdowns
joblib.dump(
    {"traffic": sorted(df["Traffic"].unique()), "weather": sorted(df["Weather"].unique())},
    "options.pkl",
)
