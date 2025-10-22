"""
Environment setup script for skin cancer detection project.
Handles installation, data download, and environment configuration.
"""

import os
import subprocess
import sys
import platform
from pathlib import Path
import requests
import zipfile
import argparse

def check_python_version():
    """Check if Python version is compatible."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 9):
        print("❌ Python 3.9+ required")
        return False
    print(f"✅ Python {version.major}.{version.minor}.{version.micro} detected")
    return True

def check_cuda_availability():
    """Check CUDA availability."""
    try:
        import torch
        if torch.cuda.is_available():
            print(f"✅ CUDA available: {torch.cuda.get_device_name(0)}")
            print(f"   CUDA version: {torch.version.cuda}")
            return True
        else:
            print("⚠️ CUDA not available, using CPU")
            return False
    except ImportError:
        print("❌ PyTorch not installed yet")
        return False

def install_requirements():
    """Install Python requirements."""
    print("📦 Installing Python requirements...")

    # Check if requirements.txt exists
    if not Path("requirements.txt").exists():
        print("❌ requirements.txt not found")
        return False

    try:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-r", "requirements.txt"
        ])
        print("✅ Requirements installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing requirements: {e}")
        return False

def create_directories():
    """Create necessary project directories."""
    directories = [
        "data/ham10000/images",
        "data/processed",
        "models",
        "outputs/experiments",
        "outputs/results",
        "logs"
    ]

    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)

    print("✅ Project directories created")

def download_ham10000_kaggle():
    """Download HAM10000 dataset from Kaggle."""
    print("📊 Downloading HAM10000 dataset from Kaggle...")

    # Check if kaggle is installed and configured
    try:
        import kaggle

        # Download dataset
        kaggle.api.dataset_download_files(
            'kmader/skin-cancer-mnist-ham10000',
            path='data/ham10000',
            unzip=True
        )

        print("✅ HAM10000 dataset downloaded successfully")
        return True

    except ImportError:
        print("❌ Kaggle package not found. Please install: pip install kaggle")
        return False
    except Exception as e:
        print(f"❌ Error downloading dataset: {e}")
        print("💡 Please ensure you have:")
        print("   1. Kaggle API token (~/.kaggle/kaggle.json)")
        print("   2. Accepted dataset terms on Kaggle website")
        return False

def setup_vscode_config():
    """Create VSCode configuration files."""
    vscode_dir = Path(".vscode")
    vscode_dir.mkdir(exist_ok=True)

    # Settings
    settings = {
        "python.defaultInterpreterPath": "./venv/Scripts/python.exe" if platform.system() == "Windows" else "./venv/bin/python",
        "python.terminal.activateEnvironment": True,
        "python.linting.enabled": True,
        "python.linting.pylintEnabled": False,
        "python.linting.flake8Enabled": True,
        "python.formatting.provider": "black",
        "python.sortImports.args": ["--profile", "black"],
        "files.exclude": {
            "**/__pycache__": True,
            "**/.pytest_cache": True,
            "**/venv": True,
            "**/.venv": True
        }
    }

    import json
    with open(vscode_dir / "settings.json", "w") as f:
        json.dump(settings, f, indent=2)

    # Launch configuration
    launch_config = {
        "version": "0.2.0",
        "configurations": [
            {
                "name": "Train Model",
                "type": "python",
                "request": "launch",
                "program": "${workspaceFolder}/scripts/train_model.py",
                "console": "integratedTerminal",
                "cwd": "${workspaceFolder}"
            },
            {
                "name": "Run Streamlit App",
                "type": "python",
                "request": "launch",
                "program": "${workspaceFolder}/venv/Scripts/streamlit.exe" if platform.system() == "Windows" else "${workspaceFolder}/venv/bin/streamlit",
                "args": ["run", "streamlit_app/app.py"],
                "console": "integratedTerminal",
                "cwd": "${workspaceFolder}"
            }
        ]
    }

    with open(vscode_dir / "launch.json", "w") as f:
        json.dump(launch_config, f, indent=2)

    print("✅ VSCode configuration created")

def main():
    """Main setup function."""
    parser = argparse.ArgumentParser(description="Setup skin cancer detection project")
    parser.add_argument("--skip-download", action="store_true", 
                       help="Skip dataset download")
    parser.add_argument("--skip-requirements", action="store_true",
                       help="Skip requirements installation")

    args = parser.parse_args()

    print("🚀 Setting up Skin Cancer Detection Project")
    print("=" * 50)

    # Check Python version
    if not check_python_version():
        sys.exit(1)

    # Create directories
    create_directories()

    # Install requirements
    if not args.skip_requirements:
        if not install_requirements():
            print("⚠️ Continue with manual installation of requirements")

    # Check CUDA after installation
    check_cuda_availability()

    # Download dataset
    if not args.skip_download:
        if not download_ham10000_kaggle():
            print("⚠️ Dataset download failed. Please download manually from:")
            print("   https://www.kaggle.com/kmader/skin-cancer-mnist-ham10000")
            print("   Extract to: data/ham10000/")

    # Setup development environment
    setup_vscode_config()

    print("\n" + "=" * 50)
    print("✅ Setup completed successfully!")
    print("\n📋 Next steps:")
    print("1. Activate virtual environment:")

    if platform.system() == "Windows":
        print("   .\venv\Scripts\activate")
    else:
        print("   source venv/bin/activate")

    print("2. Open in VSCode:")
    print("   code .")
    print("3. Run training:")
    print("   python scripts/train_model.py")
    print("4. Start Streamlit app:")
    print("   streamlit run streamlit_app/app.py")

if __name__ == "__main__":
    main()
