
import sys
import os
import numpy as np

# Add project root to path
sys.path.append(os.getcwd())

import importlib.util

def load_module_from_path(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

base_path = os.getcwd()
detector_module = load_module_from_path("detector", os.path.join(base_path, "6_detection/detector.py"))
CrossSystemDetector = detector_module.CrossSystemDetector

# Mock Log Class
class MockLog:
    def __init__(self, source):
        self.source = source
    def __repr__(self):
        return f"Log({self.source})"

def verify_cross_system():
    print("=== Verifying Cross-System Detection (Equation 4) ===\n")
    
    # Create a sequence with a dominant pattern and one anomaly
    # Pattern: 95% of the time, "A" -> "A". 
    # Anomaly: "A" -> "B" (Rare)
    
    logs = []
    # 50 transitions of A->A
    for _ in range(50):
        logs.append(MockLog("A"))
        
    # Inject anomaly in the middle
    logs.append(MockLog("B")) # A -> B (Rare!)
    
    # 50 more A->A
    for _ in range(50):
        logs.append(MockLog("A"))
        
    print(f"Total Logs: {len(logs)}")
    print(f"Sources: {logs[:5]} ... {logs[48:53]} ...")
    
    # Initialize Detector
    config = {"cross_system": {"transition_threshold": 0.1}} # strict threshold
    detector = CrossSystemDetector(config)
    
    # Detect
    flags = detector.detect(logs)
    
    print(f"\nDetected {len(flags)} Cross-System Anomalies:")
    for flag in flags:
        print(f" - Index {flag.log_index}: {flag.reason} (Score: {flag.confidence:.2f})")
        
    # Validation
    # Index 50 is 'B'. The transition A(49)->B(50) happened once. 
    # Transition A->A happened ~99 times.
    # P(B|A) = 1/100 = 0.01.
    # Threshold is 0.1, so 0.01 < 0.1 -> Anomaly!
    
    if len(flags) >= 1 and flags[0].tampering_type == "cross_system":
        print("\n✅ Cross-System Detection Verified")
    else:
        print("\n❌ Detection Failed")

if __name__ == "__main__":
    verify_cross_system()
