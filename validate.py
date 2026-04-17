#!/usr/bin/env python
"""
TALL-Detect Validation Script
Validates that all modules are properly installed and configured
"""

import sys
import os

def check_python_version():
    """Check Python version"""
    version = sys.version_info
    if version.major >= 3 and version.minor >= 8:
        print("✅ Python version: {}.{}".format(version.major, version.minor))
        return True
    else:
        print("❌ Python 3.8+ required, found {}.{}".format(version.major, version.minor))
        return False


def check_dependencies():
    """Check if required packages are installed"""
    required = [
        'numpy',
        'pandas',
        'yaml',
        'sklearn',
        'torch',
        'sentence_transformers',
        'dash',
        'plotly',
    ]
    
    missing = []
    for package in required:
        try:
            __import__(package)
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package}")
            missing.append(package)
    
    return len(missing) == 0, missing


def check_folders():
    """Check folder structure"""
    required_folders = [
        '1_data/raw',
        '1_data/processed',
        '1_data/tampered',
        '2_ingestion',
        '3_preprocessing',
        '4_normalization',
        '6_detection',
        '7_fusion',
        '8_semi_rald',
        '9_explanation',
        '10_dashboard',
    ]
    
    all_exist = True
    for folder in required_folders:
        if os.path.isdir(folder):
            print(f"✅ {folder}/")
        else:
            print(f"❌ {folder}/ (missing)")
            all_exist = False
    
    return all_exist


def check_files():
    """Check required files"""
    required_files = [
        'main.py',
        'config.yaml',
        'requirements.txt',
        '2_ingestion/reader.py',
        '3_preprocessing/parser.py',
        '4_normalization/normalize.py',
        '6_detection/detector.py',
        '7_fusion/fusion.py',
        '8_semi_rald/tampering.py',
        '9_explanation/explainer.py',
        '10_dashboard/dashboard.py',
    ]
    
    all_exist = True
    for file in required_files:
        if os.path.isfile(file):
            print(f"✅ {file}")
        else:
            print(f"❌ {file} (missing)")
            all_exist = False
    
    return all_exist


def check_modules_import():
    """Try importing all modules"""
    import importlib.util
    
    base_path = os.path.dirname(os.path.abspath(__file__))
    
    modules = [
        ("reader", "2_ingestion/reader.py"),
        ("parser", "3_preprocessing/parser.py"),
        ("normalize", "4_normalization/normalize.py"),
        ("detector", "6_detection/detector.py"),
        ("fusion", "7_fusion/fusion.py"),
        ("tampering", "8_semi_rald/tampering.py"),
        ("explainer", "9_explanation/explainer.py"),
        ("dashboard", "10_dashboard/dashboard.py"),
    ]
    
    all_import = True
    for mod_name, file_path in modules:
        try:
            spec = importlib.util.spec_from_file_location(mod_name, 
                                                           os.path.join(base_path, file_path))
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            print(f"✅ {mod_name} imports successfully")
        except Exception as e:
            print(f"❌ {mod_name} import failed: {str(e)[:60]}")
            all_import = False
    
    return all_import


def check_data():
    """Check data availability"""
    print("\nData Status:")
    print("=" * 50)
    
    # Check raw data
    raw_path = "1_data/raw"
    if os.path.isdir(raw_path):
        subdirs = os.listdir(raw_path)
        print(f"✅ Raw data folder: {len(subdirs)} subdirectories")
    else:
        print(f"❌ Raw data folder missing")
    
    # Check processed data
    proc_path = "1_data/processed"
    if os.path.isdir(proc_path):
        files = os.listdir(proc_path)
        print(f"✅ Processed data folder: {len(files)} items")
    else:
        print(f"❌ Processed data folder missing")
    
    # Check tampered
    tamp_path = "1_data/tampered"
    if os.path.isdir(tamp_path):
        subdirs = os.listdir(tamp_path)
        print(f"✅ Tampered data folder: {len(subdirs)} subdirectories")
    else:
        print(f"⚠️  Tampered data folder empty (will be populated by tampering.py)")


def main():
    """Run all validation checks"""
    print("=" * 60)
    print("TALL-DETECT VALIDATION SUITE")
    print("=" * 60)
    
    print("\n1. Python Version")
    print("=" * 50)
    py_ok = check_python_version()
    
    print("\n2. Dependencies")
    print("=" * 50)
    deps_ok, missing = check_dependencies()
    
    if not deps_ok:
        print(f"\n⚠️  Missing packages: {', '.join(missing)}")
        print("Install with: pip install -r requirements.txt")
    
    print("\n3. Folders")
    print("=" * 50)
    folders_ok = check_folders()
    
    print("\n4. Files")
    print("=" * 50)
    files_ok = check_files()
    
    print("\n5. Module Imports")
    print("=" * 50)
    imports_ok = check_modules_import()
    
    check_data()
    
    print("\n" + "=" * 60)
    print("VALIDATION SUMMARY")
    print("=" * 60)
    
    checks = {
        "Python Version": py_ok,
        "Dependencies": deps_ok,
        "Folders": folders_ok,
        "Files": files_ok,
        "Imports": imports_ok,
    }
    
    all_ok = all(checks.values())
    
    for check, status in checks.items():
        status_str = "✅" if status else "❌"
        print(f"{status_str} {check}")
    
    print("=" * 60)
    
    if all_ok:
        print("\n✅ All checks passed! Ready to run TALL-Detect")
        print("\nQuick start:")
        print("  python main.py --help")
        print("  python main.py                    # Run with defaults")
        print("  python main.py --verbose          # With debug output")
        print("  python main.py --output results   # Custom output directory")
        return 0
    else:
        print("\n❌ Some checks failed. Please fix the issues above.")
        if not deps_ok:
            print("\nInstall missing dependencies:")
            print("  pip install -r requirements.txt")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
