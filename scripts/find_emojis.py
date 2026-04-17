
import sys

with open(r'c:\Users\SHERINE\Desktop\tall_detect\10_dashboard\dashboard.py', 'r', encoding='utf-8') as f:
    results = []
    for i, line in enumerate(f, 1):
        if any(ord(c) > 127 for c in line):
            results.append(f"Line {i}: {line.strip()}")

with open(r'c:\Users\SHERINE\Desktop\tall_detect\scripts\emoji_lines.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(results))
