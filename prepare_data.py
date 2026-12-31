"""Cleaning, fitur, model, lalu simpan data dashboard ke folder data/.
Jalankan: python prepare_data.py  (butuh updated.csv di folder ini)"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

df = pd.read_csv("updated.csv")

# Cleaning: nilai tidak valid dijadikan missing
df.loc[df["Delivery_person_Age"] == 0, "Delivery_person_Age"] = np.nan
df.loc[df["Delivery_person_Ratings"] > 5, "Delivery_person_Ratings"] = np.nan
koordinat = ["Restaurant_latitude", "Restaurant_longitude",
             "Delivery_location_latitude", "Delivery_location_longitude"]
df[koordinat] = df[koordinat].abs()  # asumsi: tanda minus salah input
df.loc[(df[koordinat] < 1).any(axis=1), koordinat] = np.nan

# Fitur: jarak Haversine (km) dan jam order
la1, lo1, la2, lo2 = [np.radians(df[k]) for k in koordinat]
a = (np.sin((la2 - la1) / 2) ** 2
     + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2)
df["jarak_km"] = 2 * 6371 * np.arcsin(np.sqrt(a))
jam = df["Time_Orderd"].str.split(":", expand=True).astype(float)
df["jam_order"] = ((jam[0] * 60 + jam[1]) % 1440) // 60

# Model
num = ["Delivery_person_Age", "Delivery_person_Ratings", "jarak_km",
       "jam_order", "multiple_deliveries", "Vehicle_condition"]
cat = ["Weatherconditions", "Road_traffic_density", "Type_of_order",
       "Type_of_vehicle", "Festival", "City"]
X_train, X_val, y_train, y_val = train_test_split(
    df[num + cat], df["Time_taken(min)"], test_size=0.2, random_state=42)
prep = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), num),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
model = Pipeline([("prep", prep), ("model", RandomForestRegressor(
    n_estimators=300, min_samples_leaf=5, random_state=42))])
model.fit(X_train, y_train)

# Ekspor (tanpa ID dan koordinat)
df[num + cat + ["Time_taken(min)"]].to_csv("data/dashboard_order.csv", index=False)
pd.DataFrame({"aktual": y_val, "prediksi": model.predict(X_val)}).to_csv(
    "data/dashboard_model.csv", index=False)
imp = permutation_importance(model, X_val, y_val, n_repeats=10, random_state=42,
                             scoring="neg_mean_absolute_error")
pd.DataFrame({"fitur": num + cat, "kenaikan_mae": imp.importances_mean}).to_csv(
    "data/dashboard_fitur.csv", index=False)
