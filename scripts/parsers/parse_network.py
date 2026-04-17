import pandas as pd

in_path = "1_data/raw/network/Benign-Monday-no-metadata.parquet"
out_path = "1_data/processed/network.csv"

df = pd.read_parquet(in_path)
df["message"] = df.astype(str).agg(" ".join, axis=1)
df["source"] = "CICIDS"
df["timestamp"] = "unknown"
df["label"] = 0

df = df[["timestamp", "source", "message", "label"]]
df.to_csv(out_path, index=False)

print("✅ Network processed")
import pandas as pd

df = pd.read_parquet("1_data/raw/network/Benign-Monday-no-metadata.parquet")
df["message"] = df.astype(str).agg(" ".join, axis=1)
df["source"] = "CICIDS"
df["timestamp"] = "unknown"
df["label"] = 0

df = df[["timestamp", "source", "message", "label"]]
df.to_csv("1_data/processed/network.csv", index=False)

print("✅ Network processed")
