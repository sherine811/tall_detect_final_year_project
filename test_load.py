import sys
sys.path.insert(0, '10_dashboard')
from dashboard import load_results
import yaml

config = yaml.safe_load(open('config.yaml'))
r = load_results('output', config)
print(f'Logs loaded: {len(r["logs"])}')
print(f'Summary total_logs: {r["summary"]["total_logs"]}')
print(f'Summary tampered_logs: {r["summary"]["tampered_logs"]}')
print(f'Summary tamper_rate: {r["summary"]["tamper_rate"]}')
print(f'Detection breakdown: {r["summary"]["detection_breakdown"]}')
