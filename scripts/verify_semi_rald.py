
import sys
import os
import numpy as np
import logging

# Add project root to path
sys.path.append(os.getcwd())

import importlib.util

def load_module_from_path(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

base_path = os.getcwd()

# Load semi-supervised module
semi_module = load_module_from_path("semi_supervised", os.path.join(base_path, "8_semi_rald/semi_supervised.py"))
SemiSupervisedLearner = semi_module.SemiSupervisedLearner

def verify_semi_rald():
    print("=== Verifying SEMI-RALD Module (Section 3.10) ===\n")
    
    # Mock Config
    config = {
        "semi_supervised": {
            "enabled": True,
            "autoencoder": {
                "hidden_dim": 64,
                "latent_dim": 16,
                "epochs": 10,
                "learning_rate": 0.01
            }
        },
        "paths": {"models": "models_test"}
    }
    
    # Initialize Learner
    learner = SemiSupervisedLearner(config)
    
    # 1. Test Training
    print("--- 1. Testing Training Loop ---")
    # Generate 100 random embeddings of dim 384
    embeddings = np.random.rand(100, 384)
    
    try:
        learner.train(embeddings)
        print("✅ Training Loop Successful")
    except Exception as e:
        print(f"❌ Training Failed: {e}")
        return

    # 2. Test Reconstruction Error (Inference)
    print("\n--- 2. Testing Reconstruction Error ---")
    errors = learner.get_reconstruction_errors(embeddings)
    
    print(f"Mean Reconstruction Error: {np.mean(errors):.6f}")
    if len(errors) == 100 and np.all(errors >= 0):
        print("✅ Reconstruction Error Calculation Successful")
        
        # Check if error decreases after more training (learning check)
        initial_error = np.mean(errors)
        learner.train(embeddings) # train 10 more epochs
        new_errors = learner.get_reconstruction_errors(embeddings)
        final_error = np.mean(new_errors)
        
        print(f"Error after more training: {final_error:.6f}")
        if final_error < initial_error:
            print("✅ Model is Learning (Error decreased)")
        else:
            print("⚠️ Error didn't decrease (might need more epochs/higher LR)")
    else:
        print("❌ Error Calculation Failed")

    # 3. Test Concept Drift / Outlier Detection
    print("\n--- 3. Testing Outlier Detection ---")
    # Clean model sees low error on its own training set
    # Let's create an "outlier" (different distribution)
    outlier = np.random.rand(1, 384) * 10.0 # Scaling it up
    outlier_error = learner.get_reconstruction_errors(outlier)[0]
    
    print(f"Benign Sample Error: {np.mean(errors):.6f}")
    print(f"Outlier Sample Error: {outlier_error:.6f}")
    
    if outlier_error > np.mean(errors):
        print("✅ Outlier correctly assigned higher error")
    else:
        print("❌ Outlier detection logic failed")

if __name__ == "__main__":
    verify_semi_rald()
