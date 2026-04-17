"""
Test LLM Log Parser
"""
import sys
import os
import logging
import importlib.util
from pathlib import Path

# Add project root to path
base_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(base_path)

def load_module_from_path(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

# Load parser module dynamically
parser_path = os.path.join(base_path, "3_preprocessing", "parser.py")
parser_module = load_module_from_path("parser", parser_path)
LogParser = parser_module.LogParser

def test_llm_parser():
    print("Testing LLM Log Parser...")
    
    # Configuration with LLM enabled
    config = {
        "llm_parsing": {
            "enabled": True,
            "provider": "local",
            "model_name": "google/flan-t5-small",
            "max_length": 128,
            "prompt_template": "Parse: {log_content}"
        },
        "mask_ip": True
    }
    
    print("Initializing LogParser with local LLM...")
    try:
        parser = LogParser(config)
    except Exception as e:
        print(f"Failed to initialize parser: {e}")
        return

    sample_logs = [
        "2024-01-25 14:00:00 [INFO] System initialized successfully",
    ]
    
    print("\nParsing logs...")
    # Mocking the pipeline if transformers is not installed or acts up for the test
    if parser.llm_parser and not parser.llm_parser.pipeline and parser.llm_parser.provider == 'local':
         print("Warning: Transformers pipeline not loaded (possibly missing library). skipping actual inference test.")
    
    parsed_results = parser.parse(sample_logs)
    
    for i, res in enumerate(parsed_results):
        print(f"\nLog {i+1}:")
        print(f"Original: {res.original}")
        print(f"Structured (LLM): {res.structured}")
        
    print("\nDone!")

if __name__ == "__main__":
    test_llm_parser()
