import pandas as pd
import re

log_path = "1_data/raw/hdfs/HDFS.log"
label_path = "1_data/raw/hdfs/anomaly_label.csv"
out_path = "1_data/processed/hdfs.csv"

logs = []
pattern = re.compile(r'(\d{6})\s+(\d{6})\s+(\w+)\s+(.*)')

with open(log_path, 'r') as f:
    for line in f:
        match = pattern.match(line)
        if match:
            date, time, _, message = match.groups()
            logs.append([f"{date} {time}", "HDFS", message])

df_logs = pd.DataFrame(logs, columns=["timestamp", "source", "message"])

# default label column
df_logs["label"] = 0

df_logs.to_csv(out_path, index=False)
print("✅ HDFS processed")
import pandas as pd
import re

log_path = "1_data/raw/hdfs/HDFS.log"
label_path = "1_data/raw/hdfs/anomaly_label.csv"
out_path = "1_data/processed/hdfs.csv"

logs = []
pattern = re.compile(r'(\d{6})\s+(\d{6})\s+(\w+)\s+(.*)')

with open(log_path, 'r') as f:
    for line in f:
        match = pattern.match(line)
        if match:
            date, time, _, message = match.groups()
            logs.append([f"{date} {time}", "HDFS", message])

df_logs = pd.DataFrame(logs, columns=["timestamp", "source", "message"])

labels = pd.read_csv(label_path)
labels.columns = ["block_id", "label"]

df_logs["label"] = 0  # default normal

df_logs.to_csv(out_path, index=False)
print("✅ HDFS processed")
