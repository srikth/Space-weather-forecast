
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

FOLDER = "/content"
COLS = {0: "year", 1: "doy", 2: "hour", 16: "bz", 23: "density", 24: "speed", 40: "dst"}
MISSING = {"bz": 999.9, "density": 999.9, "speed": 9999.0, "dst": 99999}
HORIZON = 3   # predict Dst this many hours ahead
LAGS = 6      # use this many past hours of solar wind

# 1. Read every downloaded file
files = sorted(glob.glob(os.path.join(FOLDER, "omni2_2015.txt")) + glob.glob(os.path.join(FOLDER, "omni2_*.txt")))
# Remove duplicates in case glob matches the same file twice
files = list(set(files))

if len(files) < 1:
    raise SystemExit(f"No omni2_*.dat or omni2_*.txt files found in '{FOLDER}'.")
print("Using files:", [os.path.basename(f) for f in files])
df = pd.concat([pd.read_csv(f, sep=r"\s+", header=None, usecols=list(COLS)).rename(columns=COLS)
                for f in files], ignore_index=True)

# 2. Clean: time index, missing values
df.index = (pd.to_datetime(df["year"], format="%Y")
            + pd.to_timedelta(df["doy"] - 1, unit="D") + pd.to_timedelta(df["hour"], unit="h"))
for col, bad in MISSING.items():
    df.loc[df[col] >= bad * 0.99, col] = np.nan
df = df[~df.index.duplicated()].sort_index()  # in case a year is present as both .dat and .txt
df = df.interpolate(limit=6)

# 3. Features: last 6 hours of Bz, speed, density. Target: Dst 3 hours later
X = pd.DataFrame({f"{c}_lag{k}": df[c].shift(k) for c in ["bz", "speed", "density"] for k in range(LAGS)})
data = X.assign(target=df["dst"].shift(-HORIZON)).dropna()

# 4. Split by time (never shuffle): with 2+ years the last year is the test set;
#    with a single year, the last 20% of the year is the test set
years = sorted(data.index.year.unique())
if len(years) >= 2:
    train, test = data[data.index.year < years[-1]], data[data.index.year == years[-1]]
else:
    cut = int(len(data) * 0.8)
    train, test = data.iloc[:cut], data.iloc[cut:]
print(f"Train: {train.index[0].date()} to {train.index[-1].date()} ({len(train)} rows)")
print(f"Test:  {test.index[0].date()} to {test.index[-1].date()} ({len(test)} rows)")
model = HistGradientBoostingRegressor(random_state=0)
model.fit(train.drop(columns="target"), train["target"])
pred = model.predict(test.drop(columns="target"))

# 5. Results
rmse = np.sqrt(mean_squared_error(test["target"], pred))
print(f"Dst +{HORIZON}h   RMSE: {rmse:.2f} nT   R2: {r2_score(test['target'], pred):.3f}")
storm = (test["target"] < -50).values
if storm.any():
    print(f"Storm hours (Dst < -50 nT)   RMSE: "
          f"{np.sqrt(mean_squared_error(test['target'].values[storm], pred[storm])):.2f} nT")

# 6. Plot the strongest storm in the test year
k = int(np.argmin(test["target"].values))
lo, hi = max(0, k - 72), k + 72
plt.figure(figsize=(10, 4))
plt.plot(test.index[lo:hi], test["target"].values[lo:hi], label="Observed Dst")
plt.plot(test.index[lo:hi], pred[lo:hi], label="Predicted Dst")
plt.ylabel("Dst (nT)")
plt.legend()
plt.tight_layout()
plt.savefig("dst_forecast.png", dpi=150)
print("Saved dst_forecast.png")
