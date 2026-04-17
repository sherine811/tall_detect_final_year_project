
import sys
import os
import importlib.util

def load_module_from_path(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

base_path = os.getcwd()
reader_path = os.path.join(base_path, "2_ingestion/reader.py")
reader_module = load_module_from_path("reader", reader_path)
LogReader = reader_module.LogReader

reader = LogReader(os.path.join(base_path, "1_data/raw"))
reader.read_all()
summary = reader.summary()

print(f"Total Logs: {summary['total_logs']}")
print("Breakdown by Source:")
for source, count in summary['by_source'].items():
    print(f"{source}: {count}")
