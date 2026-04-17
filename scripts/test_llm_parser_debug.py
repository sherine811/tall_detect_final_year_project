"""
Test LLM Log Parser (Debug Version)
"""
import sys
import os
import importlib.util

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
    print("Testing LLM Log Parser (Debug)...")
    
    config = {
        "llm_parsing": {
            "enabled": True,
            "provider": "local",
            "model_name": "google/flan-t5-small",
            "max_length": 128,
            "prompt_template": "Extract key information (timestamp, source, message) from this log as JSON: {log_content}"
        },
        "mask_ip": True
    }
    
    parser = LogParser(config)
    
    # Access the internal LLM parser to debug
    llm = parser.llm_parser
    if not llm:
        print("LLM Parser not initialized!")
        return
        
    log_content = "2024-01-25 14:00:00 [INFO] System initialized successfully"
    print(f"\nInput Log: {log_content}")
    
    # Manually invoke to see raw output
    if llm.pipeline:
        prompt = llm.prompt_template.format(log_content=log_content)
        print(f"Prompt: {prompt}")
        output = llm.pipeline(prompt)[0]['generated_text']
        print(f"Raw LLM Output: '{output}'")
        parsed = llm._parse_json_response(output)
        print(f"Parsed JSON: {parsed}")
    else:
        print("Pipeline not available (transformers missing?)")

if __name__ == "__main__":
    test_llm_parser()
