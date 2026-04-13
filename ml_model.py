import pandas as pd
from sklearn.linear_model import LinearRegression
from datetime import datetime

# ---------- Load Data ----------
df = pd.read_csv("data.csv")

if len(df) < 5:
    print("Not enough data yet for ML")
    exit()

# ---------- Feature Engineering ----------
df["timestamp"] = pd.to_datetime(df["timestamp"])
df["hour"] = df["timestamp"].dt.hour

# Encode lighting
df["lighting_encoded"] = df["lighting"].map({
    "Dim": 0,
    "Moderate": 1,
    "Good": 2
})

# Drop rows with missing values
df = df.dropna()

# ---------- Inputs & Output ----------
X = df[["hour", "temperature", "humidity", "lighting_encoded", "occupancy"]]
y = df["occupancy"].shift(-1)   # predict next step

X = X[:-1]
y = y[:-1]

# ---------- Train Model ----------
model = LinearRegression()
model.fit(X, y)

# ---------- Predict Next 30 mins ----------
latest = X.iloc[-1].values.reshape(1, -1)
prediction = int(model.predict(latest)[0])

print("🔮 Predicted occupancy (next 30 mins):", prediction)
