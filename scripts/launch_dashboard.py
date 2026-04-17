"""
Launch TALL-Detect Dashboard using existing output results
Uses dashboard.py's own load_results function to avoid LogEntry conflicts.
"""
import os
import sys
import yaml
import importlib.util
from pathlib import Path

# Add project root to path
base_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, base_path)


def load_module_from_path(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    # Load config
    config_path = os.path.join(base_path, "config.yaml")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    output_dir = os.path.join(base_path, config["paths"]["output"])

    # Load Dashboard Module (which contains its own load_results)
    dashboard_module = load_module_from_path(
        "dashboard",
        os.path.join(base_path, "dashboard", "dashboard.py")
    )

    TALLDetectDashboard = dashboard_module.TALLDetectDashboard
    load_results = dashboard_module.load_results   # <-- use dashboard's own loader

    # Load Results using dashboard's native loader (avoids LogEntry conflicts)
    print(f"Loading results from {output_dir}...")
    results = load_results(output_dir, config)

    print(f"Loaded {len(results['logs'])} logs")
    print(f"Tampered: {results['summary']['tampered_logs']} / {results['summary']['total_logs']}")

    # Launch Dashboard
    print("\n============================================================")
    print("  TALL-Detect Enterprise Dashboard")
    print("============================================================")
    print("  Dashboard URL: http://localhost:8050")
    print("  Default Admin: admin / admin")
    print("============================================================\n")

    dashboard = TALLDetectDashboard(results, config)
    dashboard.run()


if __name__ == "__main__":
    main()
