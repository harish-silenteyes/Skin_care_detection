# =============================================================================
# Skin Cancer Detection - PowerShell Setup Script for Windows 11 + CUDA  
# =============================================================================

Write-Host "🚀 AI-Powered Skin Cancer Detection Setup" -ForegroundColor Green
Write-Host "==========================================" -ForegroundColor Green

# Function to check if command exists
function Test-Command($cmdname) {
    return [bool](Get-Command -Name $cmdname -ErrorAction SilentlyContinue)
}

# Check Python installation
if (Test-Command python) {
    Write-Host "✅ Python found" -ForegroundColor Green
    python --version
} else {
    Write-Host "❌ Python not found. Please install Python 3.9+ from python.org" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}

# Check pip
if (Test-Command pip) {
    Write-Host "✅ pip found" -ForegroundColor Green
} else {
    Write-Host "❌ pip not found. Please ensure pip is installed" -ForegroundColor Red
    Read-Host "Press Enter to exit"  
    exit 1
}

# Create virtual environment
Write-Host "📦 Creating virtual environment..." -ForegroundColor Yellow
if (Test-Path "venv") {
    Write-Host "⚠️ Virtual environment already exists, skipping creation" -ForegroundColor Yellow
} else {
    python -m venv venv
    if ($LASTEXITCODE -ne 0) {
        Write-Host "❌ Failed to create virtual environment" -ForegroundColor Red
        Read-Host "Press Enter to exit"
        exit 1
    }
    Write-Host "✅ Virtual environment created" -ForegroundColor Green
}

# Activate virtual environment
Write-Host "🔄 Activating virtual environment..." -ForegroundColor Yellow
& .\venv\Scripts\Activate.ps1

# Upgrade pip
Write-Host "📈 Upgrading pip..." -ForegroundColor Yellow
python -m pip install --upgrade pip

# Install PyTorch with CUDA
Write-Host "🧠 Installing PyTorch with CUDA 12.1 support..." -ForegroundColor Yellow
$pytorchInstall = "pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu121"
Invoke-Expression $pytorchInstall

if ($LASTEXITCODE -ne 0) {
    Write-Host "❌ Failed to install PyTorch with CUDA" -ForegroundColor Red
    Write-Host "🔄 Falling back to CPU version..." -ForegroundColor Yellow
    pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0
}

# Install requirements
Write-Host "📚 Installing remaining requirements..." -ForegroundColor Yellow
if (Test-Path "requirements.txt") {
    pip install -r requirements.txt
} else {
    Write-Host "⚠️ requirements.txt not found, creating basic requirements..." -ForegroundColor Yellow
    $requirements = @"
streamlit==1.28.1
scikit-learn==1.3.0
pandas==2.0.3
numpy==1.24.3
matplotlib==3.7.2
seaborn==0.12.2
opencv-python==4.8.0.76
Pillow==10.0.0
grad-cam==1.4.8
shap==0.42.1
plotly==5.17.0
kaggle==1.5.16
"@
    $requirements | Out-File -FilePath "requirements.txt" -Encoding UTF8
    pip install -r requirements.txt
}

# Create directories
Write-Host "📁 Creating project directories..." -ForegroundColor Yellow
$directories = @(
    "data\ham10000\images",
    "data\processed", 
    "models",
    "outputs\experiments",
    "outputs\results",
    "logs"
)

foreach ($dir in $directories) {
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
}
Write-Host "✅ Project directories created" -ForegroundColor Green

# Test PyTorch installation
Write-Host "🧪 Testing PyTorch installation..." -ForegroundColor Yellow
$testScript = @"
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
else:
    print('GPU: CPU only')
"@

python -c $testScript

# Dataset download option
$downloadData = Read-Host "📊 Do you want to download the HAM10000 dataset? (Y/N)"
if ($downloadData -eq "Y" -or $downloadData -eq "y") {
    Write-Host "📥 Downloading HAM10000 dataset..." -ForegroundColor Yellow
    $downloadScript = @"
import kaggle
try:
    kaggle.api.dataset_download_files('kmader/skin-cancer-mnist-ham10000', path='data/ham10000', unzip=True)
    print('✅ Dataset downloaded successfully!')
except Exception as e:
    print(f'❌ Failed to download dataset: {e}')
    print('💡 Please ensure you have:')
    print('   1. Kaggle API token (~/.kaggle/kaggle.json)')  
    print('   2. Accepted dataset terms on Kaggle website')
    print('   3. Or download manually from: https://www.kaggle.com/kmader/skin-cancer-mnist-ham10000')
"@
    python -c $downloadScript
} else {
    Write-Host "⚠️ Dataset download skipped. Please download manually from:" -ForegroundColor Yellow
    Write-Host "   https://www.kaggle.com/kmader/skin-cancer-mnist-ham10000" -ForegroundColor Yellow
    Write-Host "   Extract to: data/ham10000/" -ForegroundColor Yellow
}

# Setup complete
Write-Host ""
Write-Host "==========================================" -ForegroundColor Green
Write-Host "✅ Setup Complete!" -ForegroundColor Green  
Write-Host "==========================================" -ForegroundColor Green
Write-Host ""
Write-Host "📋 Next Steps:" -ForegroundColor Cyan
Write-Host ""
Write-Host "1. Activate environment:" -ForegroundColor White
Write-Host "   .\venv\Scripts\Activate.ps1" -ForegroundColor Gray
Write-Host ""
Write-Host "2. Open in VSCode:" -ForegroundColor White
Write-Host "   code ." -ForegroundColor Gray
Write-Host ""
Write-Host "3. Train model:" -ForegroundColor White
Write-Host "   python scripts/train_model.py" -ForegroundColor Gray
Write-Host ""
Write-Host "4. Run web app:" -ForegroundColor White
Write-Host "   python scripts/run_app.py" -ForegroundColor Gray
Write-Host "   OR: streamlit run streamlit_app/app.py" -ForegroundColor Gray
Write-Host ""
Write-Host "🌐 Web app will be available at: http://localhost:8501" -ForegroundColor Cyan
Write-Host ""
Write-Host "📖 See README.md for detailed usage instructions" -ForegroundColor Yellow
Write-Host ""

Read-Host "Press Enter to exit"
