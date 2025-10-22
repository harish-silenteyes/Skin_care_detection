@echo off
REM =============================================================================
REM Skin Cancer Detection - Automated Setup Script for Windows 11 + CUDA
REM =============================================================================

echo 🚀 AI-Powered Skin Cancer Detection Setup
echo ==========================================

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Python not found. Please install Python 3.9+ from python.org
    pause
    exit /b 1
)

echo ✅ Python found
python --version

REM Check if pip is available
pip --version >nul 2>&1
if errorlevel 1 (
    echo ❌ pip not found. Please ensure pip is installed
    pause
    exit /b 1
)

echo ✅ pip found

REM Create virtual environment
echo 📦 Creating virtual environment...
if exist venv (
    echo ⚠️ Virtual environment already exists, skipping creation
) else (
    python -m venv venv
    if errorlevel 1 (
        echo ❌ Failed to create virtual environment
        pause
        exit /b 1
    )
    echo ✅ Virtual environment created
)

REM Activate virtual environment
echo 🔄 Activating virtual environment...
call venv\Scripts\activate.bat
if errorlevel 1 (
    echo ❌ Failed to activate virtual environment
    pause
    exit /b 1
)

echo ✅ Virtual environment activated

REM Upgrade pip
echo 📈 Upgrading pip...
python -m pip install --upgrade pip

REM Install PyTorch with CUDA 12.1 support
echo 🧠 Installing PyTorch with CUDA 12.1 support...
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu121
if errorlevel 1 (
    echo ❌ Failed to install PyTorch with CUDA
    echo 🔄 Falling back to CPU version...
    pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0
)

REM Install other requirements
echo 📚 Installing remaining requirements...
pip install -r requirements.txt
if errorlevel 1 (
    echo ❌ Failed to install some requirements
    echo ⚠️ Please check requirements.txt and install manually if needed
)

REM Create necessary directories
echo 📁 Creating project directories...
mkdir data\ham10000\images 2>nul
mkdir data\processed 2>nul
mkdir models 2>nul
mkdir outputs\experiments 2>nul
mkdir outputs\results 2>nul
mkdir logs 2>nul
echo ✅ Project directories created

REM Test PyTorch and CUDA
echo 🧪 Testing PyTorch installation...
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only"}')"

REM Download dataset (optional)
echo 📊 Dataset Download
echo Do you want to download the HAM10000 dataset now? (requires Kaggle API)
set /p download_data="Enter Y to download, N to skip: "

if /i "%download_data%"=="Y" (
    echo 📥 Downloading HAM10000 dataset...
    python -c "import kaggle; kaggle.api.dataset_download_files('kmader/skin-cancer-mnist-ham10000', path='data/ham10000', unzip=True); print('✅ Dataset downloaded successfully!')" 2>nul || (
        echo ❌ Failed to download dataset
        echo 💡 Please ensure you have:
        echo    1. Kaggle API token (~/.kaggle/kaggle.json)
        echo    2. Accepted dataset terms on Kaggle website
        echo    3. Or download manually from: https://www.kaggle.com/kmader/skin-cancer-mnist-ham10000
    )
) else (
    echo ⚠️ Dataset download skipped. Please download manually from:
    echo    https://www.kaggle.com/kmader/skin-cancer-mnist-ham10000
    echo    Extract to: data/ham10000/
)

REM Setup complete
echo.
echo ==========================================
echo ✅ Setup Complete!
echo ==========================================
echo.
echo 📋 Next Steps:
echo.
echo 1. Activate environment:
echo    venv\Scripts\activate
echo.
echo 2. Open in VSCode:
echo    code .
echo.
echo 3. Train model:
echo    python scripts/train_model.py
echo.
echo 4. Run web app:
echo    python scripts/run_app.py
echo    OR: streamlit run streamlit_app/app.py
echo.
echo 🌐 Web app will be available at: http://localhost:8501
echo.
echo 📖 See README.md for detailed usage instructions
echo.

pause
