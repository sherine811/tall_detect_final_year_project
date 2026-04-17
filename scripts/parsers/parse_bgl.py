import pandas as pd

in_path = "1_data/raw/bgl/BGL_2k.log"
out_path = "1_data/processed/bgl.csv"

rows = []
with open(in_path) as f:
    for line in f:
        rows.append(["unknown", "BGL", line.strip(), 0])

df = pd.DataFrame(rows, columns=["timestamp", "source", "message", "label"])
df.to_csv(out_path, index=False)

print("✅ BGL processed")
import pandas as pd

in_path = "1_data/raw/bgl/BGL_2k.log"
out_path = "1_data/processed/bgl.csv"

rows = []
with open(in_path) as f:
    for line in f:
        rows.append(["unknown", "BGL", line.strip(), 0])

df = pd.DataFrame(rows, columns=["timestamp", "source", "message", "label"])
df.to_csv(out_path, index=False)

print("✅ BGL processed")
