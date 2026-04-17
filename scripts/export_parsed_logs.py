"""
Export Parsed Logs to JSON
"""
import os
import sys
import yaml
import json
import importlib.util
from dataclasses import asdict

# Add project root to path
base_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(base_path)

def load_module_from_path(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def main():
    print("Initializing export...")
    
    # Load config
    config_path = os.path.join(base_path, "config.yaml")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Output file
    output_file = os.path.join(base_path, config['paths']['output'], "parsed_logs.json")
    
    # Load modules
    reader_module = load_module_from_path("reader", os.path.join(base_path, "2_ingestion/reader.py"))
    parser_module = load_module_from_path("parser", os.path.join(base_path, "3_preprocessing/parser.py"))
    
    LogReader = reader_module.LogReader
    LogParser = parser_module.LogParser
    
    # 1. Read Logs
    print(f"Reading logs from {config['paths']['raw_data']}...")
    reader = LogReader(config['paths']['raw_data'])
    logs = reader.read_all()
    print(f"Loaded {len(logs)} logs")
    
    # 2. Parse Logs
    print("Parsing logs (this may take a moment)...")
    parser = LogParser(config)
    parsed_logs = parser.parse(logs)
    print(f"Parsed {len(parsed_logs)} logs")
    
    # 3. Export to JSON
    print(f"Saving to {output_file}...")
    
    # Convert to list of dicts
    json_output = []
    for pl in parsed_logs:
        log_dict = asdict(pl)
        # Convert datetime to string if present
        if log_dict.get('timestamp') and hasattr(log_dict['timestamp'], 'isoformat'):
            log_dict['timestamp'] = log_dict['timestamp'].isoformat()
        elif log_dict.get('timestamp'):
            log_dict['timestamp'] = str(log_dict['timestamp'])
        json_output.append(log_dict)
        
    with open(output_file, 'w') as f:
        json.dump(json_output, f, indent=2)
        
    print("Done!")

if __name__ == "__main__":
    main()
