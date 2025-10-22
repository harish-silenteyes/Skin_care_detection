"""
Quick run script for the Streamlit application.
"""

import subprocess
import sys
import os
from pathlib import Path

def main():
    """Run the Streamlit application."""

    # Check if we're in the right directory
    if not Path('streamlit_app/app.py').exists():
        print("❌ streamlit_app/app.py not found")
        print("Please run this script from the project root directory")
        return

    # Check if streamlit is installed
    try:
        import streamlit
        print("✅ Streamlit found")
    except ImportError:
        print("❌ Streamlit not found. Installing...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "streamlit"])

    # Run the application
    print("🚀 Starting Skin Cancer Detection Application...")
    print("🌐 The application will open in your default browser")
    print("📝 To stop the application, press Ctrl+C in this terminal")

    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            "streamlit_app/app.py",
            "--server.port", "8501",
            "--server.address", "localhost"
        ])
    except KeyboardInterrupt:
        print("\n👋 Application stopped")

if __name__ == "__main__":
    main()
