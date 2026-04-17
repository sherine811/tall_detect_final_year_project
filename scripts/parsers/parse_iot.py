import pandas as pd

in_path = "1_data/raw/iot/iot.csv"
out_path = "1_data/processed/iot.csv"

df = pd.read_csv(in_path)

df["message"] = df.astype(str).agg(" ".join, axis=1)
df["source"] = "TON_IoT"
df["timestamp"] = df.iloc[:, 0]
if "label" in df.columns:
    try:
        df["label"] = df["label"].astype(int)
    except Exception:
        df["label"] = -1
else:
    df["label"] = -1

df = df[["timestamp", "source", "message", "label"]]
df.to_csv(out_path, index=False)

print("✅ TON_IoT processed")
import pandas as pd

in_path = "1_data/raw/iot/iot.csv"
out_path = "1_data/processed/iot.csv"

df = pd.read_csv(in_path)

df["message"] = df.astype(str).agg(" ".join, axis=1)
df["source"] = "TON_IoT"
df["timestamp"] = df.iloc[:, 0]
df["label"] = df["label"].astype(int)

df = df[["timestamp", "source", "message", "label"]]
df.to_csv(out_path, index=False)

print("✅ TON_IoT processed")
