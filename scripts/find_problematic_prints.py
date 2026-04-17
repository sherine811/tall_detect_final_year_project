
import sys
import re

results = []
with open(r'c:\Users\SHERINE\Desktop\tall_detect\10_dashboard\dashboard.py', 'r', encoding='utf-8') as f:
    for i, line in enumerate(f, 1):
        if 'print(' in line and any(ord(c) > 127 for c in line):
            results.append(f"Line {i}: {line.strip()}")

with open(r'c:\Users\SHERINE\Desktop\tall_detect\scripts\problematic_prints.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(results))
