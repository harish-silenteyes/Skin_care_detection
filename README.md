# AI-Powered Multi-Modal Skin Cancer Detection System

🔬 **Advanced deep learning framework combining dermatoscopic image analysis with clinical metadata for early detection and prognosis of skin cancer.**

## 🌟 Features

- **Multi-Modal Architecture**: Combines CNN image analysis with clinical metadata
- **Explainable AI**: Grad-CAM visualizations and SHAP feature importance
- **Attention Fusion**: Intelligent fusion of image and clinical features
- **Web Interface**: Interactive Streamlit application
- **Production Ready**: Docker support and comprehensive testing
- **CUDA Support**: GPU acceleration for training and inference

## 🏗️ Architecture

```
📊 Data Sources
├── Dermatoscopic Images (HAM10000)
├── Clinical Metadata (age, sex, localization)

🧠 AI Model Layer  
├── 🖼️ Image CNN (ResNet18/EfficientNet)
├── 📋 Metadata MLP
├── 🎯 Attention Fusion Layer
├── 🔮 Final Classification

🔍 Explainability Layer
├── 🎨 Grad-CAM Heatmaps  
├── 📊 SHAP Feature Analysis
├── ⚖️ Attention Weights

🌐 Deployment Layer
├── 🖥️ Streamlit Web App
├── 🐳 Docker Containers
├── ☁️ Cloud Ready
```

## 🚀 Quick Start

### Prerequisites

- **Windows 11** with CUDA-capable GPU
- **Python 3.9+** 
- **CUDA 12.1+**
- **Git**
- **VSCode** (recommended)

### 1️⃣ Clone and Setup

```bash
# Clone the repository
git clone <your-repo-url>
cd skin-cancer-detection

# Create virtual environment
python -m venv venv

# Activate environment (Windows)
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2️⃣ Automatic Setup (Recommended)

```bash
# Run complete setup script
python scripts/setup_environment.py

# This will:
# ✅ Verify Python and CUDA
# ✅ Install all dependencies with CUDA PyTorch
# ✅ Download HAM10000 dataset
# ✅ Setup VSCode configuration
# ✅ Initialize git repository
```

### 3️⃣ Manual Setup (Alternative)

<details>
<summary>Click to expand manual setup steps</summary>

#### Install PyTorch with CUDA 12.1
```bash
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu121
```

#### Download Dataset
1. Create Kaggle account and get API token
2. Place `kaggle.json` in `~/.kaggle/`
3. Download HAM10000:
```bash
kaggle datasets download -d kmader/skin-cancer-mnist-ham10000 -p data/ham10000 --unzip
```

#### Verify Setup
```python
import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
```
</details>

### 4️⃣ Train the Model

```bash
# Train with default settings
python scripts/train_model.py

# Train with custom parameters
python scripts/train_model.py --epochs 100 --batch-size 64 --lr 0.001 --model efficientnet_b0 --fusion attention
```

### 5️⃣ Launch Web Application

```bash
# Quick launch
python scripts/run_app.py

# Manual launch
streamlit run streamlit_app/app.py --server.port 8501
```

🌐 **Application will open at:** http://localhost:8501

## 📁 Project Structure

```
skin-cancer-detection/
├── 📊 data/                          # Dataset storage
│   ├── ham10000/                     # HAM10000 dataset  
│   │   ├── images/                   # Dermatoscopic images
│   │   └── HAM10000_metadata.csv     # Clinical metadata
│   └── processed/                    # Preprocessed data
├── 🧠 src/                           # Source code
│   ├── data_preprocessing.py         # Data loading & preprocessing
│   ├── fusion_model.py               # Multi-modal model architecture
│   ├── explainability.py             # Grad-CAM & SHAP implementation
│   └── utils.py                      # Utility functions
├── 🌐 streamlit_app/                 # Web application
│   ├── app.py                        # Main Streamlit app
│   └── pages/                        # Additional pages
├── 🔧 scripts/                       # Automation scripts
│   ├── setup_environment.py          # Complete setup
│   ├── train_model.py                # Model training
│   └── run_app.py                    # Quick app launcher
├── 📝 notebooks/                     # Jupyter notebooks
│   ├── 01_data_exploration.ipynb     # Dataset analysis
│   ├── 02_model_development.ipynb    # Model experimentation
│   └── 03_explainability_analysis.ipynb # XAI analysis
├── 💾 models/                        # Trained models
├── 🐳 docker/                        # Docker configuration
├── 🧪 tests/                         # Unit tests
├── 📋 requirements.txt               # Python dependencies
├── 🔧 environment.yml                # Conda environment
└── 📖 README.md                      # This file
```

## 🎯 Usage Guide

### Web Application Interface

1. **📸 Upload Image**: Select dermatoscopic image of skin lesion
2. **👤 Enter Metadata**: Provide patient age, sex, and lesion location  
3. **⚙️ Configure Analysis**: Choose visualization options
4. **🔍 Analyze**: Click analyze button for AI prediction
5. **📊 Review Results**: Examine prediction, confidence, and explanations
6. **💾 Download Report**: Save analysis results

### Key Features

- **🎯 Binary Classification**: Benign vs Malignant
- **🔍 Visual Explanations**: Grad-CAM heatmaps show AI focus areas
- **📈 Feature Importance**: SHAP analysis of clinical factors
- **⚖️ Attention Weights**: See how image vs metadata influences decision
- **📊 Confidence Scoring**: Risk assessment with thresholds
- **💾 Export Results**: Download analysis reports

### Model Training

```bash
# Basic training
python scripts/train_model.py

# Advanced options
python scripts/train_model.py \
    --data-dir data/ham10000 \
    --model efficientnet_b0 \
    --fusion attention \
    --epochs 50 \
    --batch-size 32 \
    --lr 0.001 \
    --output-dir outputs/experiments
```

## 🔧 Development Setup

### VSCode Configuration

The setup script creates optimal VSCode settings:

- **Python interpreter** pointing to virtual environment
- **Debugging configurations** for training and app
- **Extensions recommendations** for Python development
- **Code formatting** with Black and import sorting

### Opening in VSCode

```bash
# After setup, open project in VSCode
code .

# Use Ctrl+Shift+P to access:
# - Python: Select Interpreter
# - Python: Create Environment
# - Run and Debug configurations
```

### Debugging

Use VSCode debug configurations:

- **"Train Model"**: Debug training script
- **"Run Streamlit App"**: Debug web application
- Set breakpoints in source code for step-by-step debugging

## 📊 Model Architecture Details

### Image Processing Pipeline

1. **Input**: 224×224 RGB dermatoscopic images
2. **Augmentation**: Random rotation, flip, crop, color jitter
3. **Normalization**: ImageNet statistics
4. **Backbone**: ResNet18/EfficientNet/MobileNet pre-trained
5. **Features**: 512-dimensional image embeddings

### Clinical Data Processing

1. **Features**: Age (normalized), Sex (encoded), Localization (encoded)
2. **Network**: Multi-layer perceptron with batch normalization
3. **Output**: 128-dimensional metadata embeddings

### Fusion Strategies

- **Early Fusion**: Concatenate inputs before processing
- **Late Fusion**: Combine predictions from separate models
- **Attention Fusion**: Learn optimal feature combination weights

### Explainability Methods

- **Grad-CAM**: Gradient-weighted activation mapping for images
- **SHAP**: Shapley values for metadata feature importance
- **Attention**: Learned weights showing modality importance

## 📈 Performance Metrics

The system tracks comprehensive metrics:

- **Accuracy**: Overall correct predictions
- **AUC-ROC**: Area under receiver operating curve
- **Precision/Recall**: Class-specific performance
- **Sensitivity/Specificity**: Medical diagnostic metrics

## 🐳 Docker Deployment

```bash
# Build container
docker build -f docker/Dockerfile -t skin-cancer-detection .

# Run application
docker run -p 8501:8501 skin-cancer-detection

# With GPU support
docker run --gpus all -p 8501:8501 skin-cancer-detection
```

## 🧪 Testing

```bash
# Run all tests
python -m pytest tests/

# Run specific test
python -m pytest tests/test_model.py

# Run with coverage
python -m pytest --cov=src tests/
```

## 📚 Dataset Information

**HAM10000 Dataset**:
- **10,015 dermatoscopic images** across 7 diagnostic categories
- **Clinical metadata**: Age, sex, anatomical location
- **Ground truth**: Histopathology confirmed diagnoses
- **Binary task**: Melanoma vs Non-melanoma classification

**Data Distribution**:
- Melanocytic nevi: 6,705 (67%)
- Melanoma: 1,113 (11%) 
- Benign keratosis: 1,099 (11%)
- Basal cell carcinoma: 514 (5%)
- Actinic keratoses: 327 (3%)
- Vascular lesions: 142 (1.5%)
- Dermatofibroma: 115 (1%)

## ⚠️ Important Notes

### Medical Disclaimer
⚠️ **This system is for educational and research purposes only. Always consult qualified healthcare professionals for medical diagnosis and treatment decisions.**

### Data Privacy
- No patient data is stored by the application
- All analysis is performed locally
- Uploaded images are processed in memory only

### Performance Considerations
- **GPU Recommended**: Training requires CUDA-capable GPU
- **Memory Requirements**: 8GB+ RAM for training, 4GB+ for inference  
- **Storage**: ~2GB for dataset, additional space for models/outputs

## 🛠️ Troubleshooting

### Common Issues

**CUDA Not Available**
```bash
# Verify CUDA installation
nvcc --version
nvidia-smi

# Reinstall PyTorch with CUDA
pip uninstall torch torchvision torchaudio
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu121
```

**Dataset Download Issues**
```bash
# Manual download from Kaggle
# 1. Go to: https://www.kaggle.com/kmader/skin-cancer-mnist-ham10000
# 2. Download and extract to data/ham10000/
# 3. Verify structure: data/ham10000/HAM10000_metadata.csv exists
```

**Import Errors**
```bash
# Add src to Python path
export PYTHONPATH="${PYTHONPATH}:${PWD}/src"  # Linux/Mac
set PYTHONPATH=%PYTHONPATH%;%CD%\src         # Windows
```

**Streamlit App Not Loading**
```bash
# Check if all dependencies installed
pip install -r requirements.txt

# Run with verbose output
streamlit run streamlit_app/app.py --logger.level=debug
```

### System Requirements

**Minimum Requirements**:
- Python 3.9+
- 8GB RAM  
- 5GB free storage
- CPU-only inference supported

**Recommended Requirements**:
- Python 3.10+
- 16GB+ RAM
- NVIDIA GPU with 8GB+ VRAM
- CUDA 12.1+
- 10GB+ free storage

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/new-feature`)
3. Commit changes (`git commit -am 'Add new feature'`)
4. Push to branch (`git push origin feature/new-feature`)
5. Create Pull Request

## 📄 License

This project is licensed under the MIT License - see LICENSE file for details.

## 🙏 Acknowledgments

- **HAM10000 Dataset**: Tschandl et al., Harvard Dataverse
- **PyTorch Community**: Deep learning framework
- **Streamlit**: Web application framework  
- **Grad-CAM**: Selvaraju et al., ICCV 2017
- **SHAP**: Lundberg & Lee, NIPS 2017

## 📞 Support

For issues and questions:

1. **Check troubleshooting section** above
2. **Search existing issues** in repository
3. **Create new issue** with detailed description
4. **Provide system information** and error logs

---

**🔬 Built with ❤️ for advancing medical AI and early cancer detection**
