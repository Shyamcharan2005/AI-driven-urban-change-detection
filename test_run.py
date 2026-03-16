"""
Quick test to verify the app can be imported and run
"""
import os
import sys

print("Current directory:", os.getcwd())
print("Python path:", sys.path[:3])

try:
    # Change to script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    print(f"Changed to: {os.getcwd()}")
    
    # Try importing
    print("\nTrying to import app...")
    from app import app
    print("[OK] App imported successfully!")
    
    print("\nTrying to import config...")
    from config import FLASK_HOST, FLASK_PORT
    print(f"[OK] Config imported! Host: {FLASK_HOST}, Port: {FLASK_PORT}")
    
    print("\n[OK] All imports successful! The app should work.")
    
except Exception as e:
    print(f"\n[ERROR] Error: {e}")
    import traceback
    traceback.print_exc()
    input("\nPress Enter to exit...")

