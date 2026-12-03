from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import Holt, SimpleExpSmoothing
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "monthly_connections.csv", parse_dates=["date"])
y = df["connections"].astype(float).to_numpy()
train, test = y[:-6], y[-6:]
forecasts = {
    "Naive": np.repeat(train[-1], len(test)),
    "Seasonal naive": np.array([train[-12+i] for i in range(len(test))]),
    "SES": SimpleExpSmoothing(train, initialization_method="estimated").fit().forecast(len(test)),
    "Holt": Holt(train, initialization_method="estimated").fit(optimized=True).forecast(len(test)),
}
for name, pred in forecasts.items():
    mae = mean_absolute_error(test, pred)
    rmse = np.sqrt(mean_squared_error(test, pred))
    mape = np.mean(np.abs((test-pred)/test))*100
    print(f"{name}: MAE={mae:.2f}; RMSE={rmse:.2f}; MAPE={mape:.2f}%")

plt.figure(figsize=(9,4))
plt.plot(df.date, y, marker="o")
plt.axvline(df.date.iloc[-6], linestyle="--")
plt.grid(alpha=.25)
plt.tight_layout()
plt.savefig(ROOT / "figures" / "series.png", dpi=220)
