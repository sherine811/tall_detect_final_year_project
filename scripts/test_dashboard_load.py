"""
Diagnostic script to test dashboard data loading
"""
import sys
import yaml
import importlib.util
from pathlib import Path

# Load the dashboard module
base_path = Path(__file__).parent.parent
dashboard_path = base_path / "10_dashboard" / "dashboard.py"

spec = importlib.util.spec_from_file_location("dashboard", str(dashboard_path))
dashboard_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dashboard_module)
load_results = dashboard_module.load_results

# Load config
base_path = Path(__file__).parent.parent
config_path = base_path / "config.yaml"

with open(config_path, 'r') as f:
    config = yaml.safe_load(f)

output_dir = base_path / config['paths']['output']

print(f"Loading results from: {output_dir}")
print("=" * 60)

results = load_results(str(output_dir), config)

print("\n📊 SUMMARY:")
print(f"  Total Logs: {results['summary']['total_logs']}")
print(f"  Tampered Logs: {results['summary']['tampered_logs']}")
print(f"  Tamper Rate: {results['summary']['tamper_rate']:.2%}")
print(f"  Detection Breakdown: {results['summary']['detection_breakdown']}")

print("\n📁 DATA COUNTS:")
print(f"  Logs loaded: {len(results['logs'])}")
print(f"  Fusion scores loaded: {len(results['fusion_scores'])}")
print(f"  Detection flags loaded: {len(results['detection_flags'])}")

print("\n🌍 INGESTION META:")
print(f"  Sources count: {results['ingestion_meta']['sources_count']}")
print(f"  Time range: {results['ingestion_meta']['time_start']} to {results['ingestion_meta']['time_end']}")
print(f"  Raw stats: {results['ingestion_meta'].get('raw_stats', {})}")

if len(results['logs']) > 0:
    print(f"\n✅ First log sample:")
    print(f"  Source: {results['logs'][0].source}")
    print(f"  Content: {results['logs'][0].content[:100]}...")
else:
    print("\n❌ NO LOGS LOADED!")
