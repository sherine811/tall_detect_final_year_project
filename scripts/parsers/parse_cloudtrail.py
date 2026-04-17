import json
import pandas as pd
import os

in_path = "1_data/raw/cloudtrail/cloudtrail.json"
out_path = "1_data/processed/cloudtrail.csv"

os.makedirs(os.path.dirname(out_path), exist_ok=True)

if not os.path.exists(in_path):
    # write empty CSV with header so downstream steps can proceed
    df_empty = pd.DataFrame(columns=["timestamp", "source", "message", "label"])
    df_empty.to_csv(out_path, index=False)
    print("⚠️  CloudTrail raw file not found; wrote empty cloudtrail.csv")
else:
    rows = []
    with open(in_path) as f:
        data = json.load(f)

    for event in data.get("Records", []):
        ts = event.get("eventTime", "")
        msg = f"{event.get('eventSource')} {event.get('eventName')}"
        rows.append([ts, "CloudTrail", msg, -1])

    df = pd.DataFrame(rows, columns=["timestamp", "source", "message", "label"])
    df.to_csv(out_path, index=False)
    print("✅ CloudTrail processed")
