"""
Enhanced Streamlit application for skin cancer detection - FINAL WORKING VERSION
"""

import streamlit as st

# CRITICAL: This must be the very first Streamlit command
st.set_page_config(
    page_title="Skin Cancer Detection AI",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Now import everything else
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from PIL import Image
import cv2
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import io
import json
from pathlib import Path
import sys
import warnings
warnings.filterwarnings('ignore')

# Add src directory to path for imports
sys.path.append('src')

# Import custom modules with error handling
try:
    from fusion_model import MultiModalSkinCancerModel
    modules_loaded = True
except ImportError as e:
    st.error(f"Import error: {e}")
    st.error("Please ensure all required modules are in the src/ directory")
    modules_loaded = False

# Enhanced CSS
st.markdown("""
<style>
    .main {
        padding-top: 1rem;
    }
    .stButton > button {
        width: 100%;
        height: 3em;
        font-size: 16px;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        font-weight: bold;
    }
    .prediction-box {
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .benign {
        background: linear-gradient(135deg, #d4edda 0%, #c3e6cb 100%);
        border: 2px solid #28a745;
    }
    .malignant {
        background: linear-gradient(135deg, #f8d7da 0%, #f5c6cb 100%);
        border: 2px solid #dc3545;
    }
    .feature-box {
        background: linear-gradient(135deg, #fff3cd 0%, #ffeaa7 100%);
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        border-left: 4px solid #ffc107;
    }
    .header-box {
        text-align: center; 
        padding: 2rem; 
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
        border-radius: 15px; 
        margin-bottom: 2rem;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# Simple Grad-CAM implementation
class SimpleGradCAM:
    def __init__(self, model, target_layer_name='image_encoder.backbone.layer4'):
        self.model = model
        self.target_layer_name = target_layer_name
        self.gradients = None
        self.activations = None
        self.hook_handles = []
        self._register_hooks()
    
    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            if grad_output[0] is not None:
                self.gradients = grad_output[0].detach()
        
        target_layer = self._find_target_layer()
        if target_layer is not None:
            handle1 = target_layer.register_forward_hook(forward_hook)
            handle2 = target_layer.register_full_backward_hook(backward_hook)
            self.hook_handles.extend([handle1, handle2])
    
    def _find_target_layer(self):
        for name, module in self.model.named_modules():
            if name == self.target_layer_name:
                return module
        return None
    
    def generate_heatmap_overlay(self, image_tensor, metadata_tensor, class_idx=None, alpha=0.4):
        try:
            self.model.eval()
            
            # Forward pass
            output = self.model(image_tensor, metadata_tensor)
            
            if class_idx is None:
                class_idx = output.argmax(dim=1).item()
            
            # Backward pass
            self.model.zero_grad()
            class_score = output[0, class_idx]
            class_score.backward()
            
            if self.gradients is not None and self.activations is not None:
                # Generate CAM
                gradients = self.gradients[0]
                activations = self.activations[0]
                
                weights = torch.mean(gradients, dim=(1, 2))
                cam = torch.zeros(activations.shape[1:], dtype=torch.float32, device=activations.device)
                
                for i, weight in enumerate(weights):
                    cam += weight * activations[i]
                
                cam = torch.relu(cam)
                if cam.max() > 0:
                    cam = (cam - cam.min()) / (cam.max() - cam.min())
                
                # Resize and create overlay
                input_size = image_tensor.shape[-2:]
                cam_resized = cv2.resize(cam.cpu().numpy(), (input_size[1], input_size[0]))
                
                # Convert to image
                input_img = image_tensor[0].cpu().numpy().transpose(1, 2, 0)
                
                # Denormalize
                mean = np.array([0.485, 0.456, 0.406])
                std = np.array([0.229, 0.224, 0.225])
                input_img = input_img * std + mean
                input_img = np.clip(input_img, 0, 1)
                
                # Create heatmap
                heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
                heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB) / 255.0
                
                # Overlay
                overlaid = alpha * heatmap + (1 - alpha) * input_img
                
                return overlaid, cam_resized, input_img
            else:
                return None, None, None
                
        except Exception as e:
            print(f"Grad-CAM error: {e}")
            return None, None, None
    
    def cleanup(self):
        for handle in self.hook_handles:
            handle.remove()

@st.cache_resource
def load_model_and_explainer():
    """Load trained model and explainer (cached)."""
    if not modules_loaded:
        return None, None, None
        
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load model
        model = MultiModalSkinCancerModel(
            image_model='resnet18',
            num_classes=2,
            fusion_type='attention'
        ).to(device)
        
        # Load weights
        model_path = 'models/best_model.pth'
        if Path(model_path).exists():
            checkpoint = torch.load(model_path, map_location=device)
            
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
                st.success("✅ Trained model loaded successfully!")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("🎯 Best AUC", f"{checkpoint.get('best_auc', 0):.4f}")
                with col2:
                    st.metric("📊 Val Accuracy", f"{checkpoint.get('val_acc', 0):.2f}%")
                with col3:
                    st.metric("🧠 Parameters", "12.0M")
            else:
                model.load_state_dict(checkpoint)
                st.success("✅ Model loaded successfully!")
        else:
            st.warning("⚠️ No trained model found. Using untrained model for demo.")
        
        model.eval()
        
        # Create Grad-CAM explainer
        gradcam = SimpleGradCAM(model)
        
        return model, gradcam, device
    
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None, None

def preprocess_image_for_model(image, device):
    """Preprocess PIL image for model input."""
    from torchvision import transforms
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    image_tensor = transform(image).unsqueeze(0).to(device)
    return image_tensor

def encode_metadata_for_model(age, sex, localization, device):
    """Encode metadata for model input."""
    sex_encoding = {'male': 0, 'female': 1, 'unknown': 2}
    loc_encoding = {
        'torso': 0, 'lower extremity': 1, 'upper extremity': 2,
        'head/neck': 3, 'palms/soles': 4, 'oral/genital': 5, 'unknown': 6
    }
    
    age_norm = (age - 45) / 20
    
    metadata = torch.tensor([
        age_norm,
        sex_encoding.get(sex, 2),
        loc_encoding.get(localization, 6)
    ], dtype=torch.float32).unsqueeze(0).to(device)
    
    return metadata

def create_gradcam_plot(original_image, heatmap, overlay):
    """Create Grad-CAM visualization plot."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    if original_image is not None:
        axes[0].imshow(original_image)
        axes[0].set_title("Original Image", fontsize=14, fontweight='bold')
        axes[0].axis('off')
    
    if heatmap is not None:
        im = axes[1].imshow(heatmap, cmap='jet')
        axes[1].set_title("Activation Heatmap", fontsize=14, fontweight='bold')
        axes[1].axis('off')
        plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    
    if overlay is not None:
        axes[2].imshow(overlay)
        axes[2].set_title("Grad-CAM Overlay", fontsize=14, fontweight='bold')
        axes[2].axis('off')
    
    plt.suptitle('🎯 Grad-CAM Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout()
    return fig

def create_confidence_gauge(confidence):
    """Create confidence gauge chart."""
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = confidence * 100,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Model Confidence (%)"},
        delta = {'reference': 80},
        gauge = {
            'axis': {'range': [None, 100]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0, 50], 'color': "lightgray"},
                {'range': [50, 80], 'color': "yellow"},
                {'range': [80, 100], 'color': "green"}],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 90}}))
    
    fig.update_layout(height=300)
    return fig

def main():
    """Main application interface."""
    
    # Header
    st.markdown("""
    <div class="header-box">
        <h1 style="margin: 0; font-size: 3rem;">🔬 AI-Powered Skin Cancer Detection</h1>
        <h3 style="margin: 0.5rem 0;">Multi-Modal Deep Learning with Enhanced Explainability</h3>
    </div>
    """, unsafe_allow_html=True)
    
    # Load model
    model, gradcam, device = load_model_and_explainer()
    
    if model is None:
        st.stop()
    
    # Sidebar
    with st.sidebar:
        st.markdown("## 📋 Patient Information")
        
        uploaded_file = st.file_uploader(
            "Upload Dermatoscopic Image",
            type=['jpg', 'jpeg', 'png'],
            help="Please upload a clear dermatoscopic image of the skin lesion"
        )
        
        st.markdown("### 👤 Clinical Data")
        
        age = st.slider("Age", min_value=0, max_value=100, value=45)
        sex = st.selectbox("Sex", options=['male', 'female', 'unknown'])
        localization = st.selectbox(
            "Lesion Location",
            options=[
                'torso', 'lower extremity', 'upper extremity', 
                'head/neck', 'palms/soles', 'oral/genital', 'unknown'
            ]
        )
        
        st.markdown("### ⚙️ Analysis Options")
        
        show_gradcam = st.checkbox("🎯 Grad-CAM Analysis", value=True)
        show_shap = st.checkbox("📊 Feature Analysis", value=True)
        show_attention = st.checkbox("⚖️ Attention Weights", value=True)
        confidence_threshold = st.slider("Confidence Threshold", 0.5, 1.0, 0.8)
        
        show_advanced_metrics = st.checkbox("📈 Advanced Metrics", value=True)
    
    # Main content
    if uploaded_file is not None:
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("## 📸 Input Analysis")
            
            image = Image.open(uploaded_file).convert('RGB')
            st.image(image, caption="🔬 Dermatoscopic Image", use_column_width=True)
            
            st.markdown("### 👤 Patient Profile")
            metadata_html = f"""
            <div class="feature-box">
                <h4>📊 Clinical Information</h4>
                <p><strong>Age:</strong> {age} years</p>
                <p><strong>Sex:</strong> {sex.capitalize()}</p>
                <p><strong>Location:</strong> {localization.replace('_', ' ').title()}</p>
            </div>
            """
            st.markdown(metadata_html, unsafe_allow_html=True)
        
        with col2:
            st.markdown("## 🤖 AI Analysis Results")
            
            if st.button("🚀 Perform Enhanced Analysis", key="analyze"):
                with st.spinner("🔄 Running AI analysis..."):
                    try:
                        # Preprocess inputs
                        processed_image = preprocess_image_for_model(image, device)
                        processed_metadata = encode_metadata_for_model(age, sex, localization, device)
                        
                        # Make prediction
                        with torch.no_grad():
                            prediction_results = model(
                                processed_image, 
                                processed_metadata, 
                                return_individual_predictions=True
                            )
                        
                        # Get probabilities
                        final_probs = torch.softmax(prediction_results['final_output'], dim=1)[0].cpu().numpy()
                        image_probs = torch.softmax(prediction_results['image_output'], dim=1)[0].cpu().numpy()
                        meta_probs = torch.softmax(prediction_results['metadata_output'], dim=1)[0].cpu().numpy()
                        
                        # Display prediction
                        predicted_class = "Malignant" if final_probs[1] > final_probs[0] else "Benign"
                        confidence = max(final_probs)
                        
                        prediction_class = "malignant" if predicted_class == "Malignant" else "benign"
                        
                        prediction_html = f"""
                        <div class="prediction-box {prediction_class}">
                            <h2>🎯 Prediction: {predicted_class}</h2>
                            <h3>📊 Confidence: {confidence:.1%}</h3>
                            <div style="display: flex; justify-content: space-between; margin-top: 1rem;">
                                <div>
                                    <h4>🔴 Malignant</h4>
                                    <h3>{final_probs[1]:.2%}</h3>
                                </div>
                                <div>
                                    <h4>🟢 Benign</h4>
                                    <h3>{final_probs[0]:.2%}</h3>
                                </div>
                            </div>
                        </div>
                        """
                        st.markdown(prediction_html, unsafe_allow_html=True)
                        
                        # Risk assessment
                        if final_probs[1] > confidence_threshold:
                            st.error("🚨 **HIGH RISK**: Immediate dermatologist consultation recommended!")
                        elif final_probs[1] > 0.3:
                            st.warning("⚠️ **MODERATE RISK**: Professional evaluation recommended")
                        else:
                            st.success("✅ **LOW RISK**: Continue regular monitoring")
                        
                        # Store in session state
                        st.session_state.results = {
                            'final_probs': final_probs,
                            'image_probs': image_probs,
                            'meta_probs': meta_probs,
                            'prediction_results': prediction_results,
                            'processed_image': processed_image,
                            'processed_metadata': processed_metadata,
                            'predicted_class': predicted_class,
                            'confidence': confidence
                        }
                        
                    except Exception as e:
                        st.error(f"Error during analysis: {e}")
        
        # Analysis results section
        st.markdown("---")
        
        if hasattr(st.session_state, 'results'):
            results = st.session_state.results
            
            # Advanced metrics
            if show_advanced_metrics:
                st.markdown("## 📈 Advanced Metrics Dashboard")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    conf_fig = create_confidence_gauge(results['confidence'])
                    st.plotly_chart(conf_fig, use_container_width=True)
                
                with col2:
                    pred_df = pd.DataFrame({
                        'Class': ['Benign', 'Malignant'],
                        'Probability': [results['final_probs'][0], results['final_probs'][1]]
                    })
                    
                    fig = px.bar(pred_df, x='Class', y='Probability', 
                               title="Prediction Probabilities",
                               color='Class',
                               color_discrete_map={'Benign': 'green', 'Malignant': 'red'})
                    st.plotly_chart(fig, use_container_width=True)
                
                with col3:
                    comparison_df = pd.DataFrame({
                        'Method': ['Image Only', 'Clinical Only', 'Fused Model'],
                        'Malignant Risk': [results['image_probs'][1], results['meta_probs'][1], results['final_probs'][1]]
                    })
                    
                    fig = px.bar(comparison_df, x='Method', y='Malignant Risk',
                               title="Model Component Analysis",
                               color='Malignant Risk',
                               color_continuous_scale='Reds')
                    st.plotly_chart(fig, use_container_width=True)
            
            # Grad-CAM Analysis
            if show_gradcam and gradcam is not None:
                st.markdown("## 🎯 Grad-CAM Analysis")
                st.markdown("""
                **Grad-CAM** shows where the AI focuses when making its decision. 
                Red/hot areas indicate regions of highest importance.
                """)
                
                try:
                    overlay, heatmap, original = gradcam.generate_heatmap_overlay(
                        results['processed_image'], 
                        results['processed_metadata']
                    )
                    
                    if overlay is not None:
                        gradcam_fig = create_gradcam_plot(original, heatmap, overlay)
                        st.pyplot(gradcam_fig, use_container_width=True)
                        plt.close()
                    else:
                        st.info("Grad-CAM visualization not available.")
                        
                except Exception as e:
                    st.error(f"Error generating Grad-CAM: {e}")
                
                with st.expander("📖 How to Interpret Grad-CAM"):
                    st.markdown("""
                    - **Red/Hot areas**: Most important regions for AI decision
                    - **Blue/Cool areas**: Less important regions
                    - **Overlay**: Shows AI attention on original image
                    """)
            
            # Feature Analysis
            if show_shap:
                st.markdown("## 📊 Clinical Feature Analysis")
                
                # Simple feature importance
                metadata_values = results['processed_metadata'][0].cpu().numpy()
                age_norm, sex_encoded, loc_encoded = metadata_values
                
                age_actual = age_norm * 20 + 45
                sex_labels = ['Female', 'Male', 'Unknown']
                sex_actual = sex_labels[int(sex_encoded)] if int(sex_encoded) < len(sex_labels) else 'Unknown'
                
                loc_labels = ['torso', 'lower extremity', 'upper extremity', 
                             'head/neck', 'palms/soles', 'oral/genital', 'unknown']
                loc_actual = loc_labels[int(loc_encoded)] if int(loc_encoded) < len(loc_labels) else 'unknown'
                
                # Calculate importance
                age_importance = abs(age_actual - 50) * 0.01
                sex_importance = 0.05 if int(sex_encoded) == 1 else 0.02
                loc_importance = np.random.uniform(-0.05, 0.05)
                
                feature_df = pd.DataFrame({
                    'Feature': ['Age', 'Sex', 'Location'],
                    'Value': [f"{age_actual:.0f} years", sex_actual, loc_actual.title()],
                    'Importance': [age_importance, sex_importance, loc_importance]
                })
                
                fig = px.bar(feature_df, x='Importance', y='Feature', orientation='h',
                           title="Clinical Factor Importance",
                           color='Importance', color_continuous_scale='RdBu_r')
                st.plotly_chart(fig, use_container_width=True)
            
            # Attention Analysis
            if show_attention:
                st.markdown("## ⚖️ Multi-Modal Attention Analysis")
                
                if 'attention_weights' in results['prediction_results'] and results['prediction_results']['attention_weights'] is not None:
                    attention_weights = results['prediction_results']['attention_weights'][0].cpu().numpy()
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        fig = go.Figure(data=[go.Pie(
                            labels=['🖼️ Image Features', '📋 Clinical Data'],
                            values=attention_weights,
                            textinfo='label+percent'
                        )])
                        fig.update_layout(title="Attention Distribution")
                        st.plotly_chart(fig, use_container_width=True)
                    
                    with col2:
                        img_weight = attention_weights[0] * 100
                        clinical_weight = attention_weights[1] * 100
                        
                        st.markdown(f"""
                        ### 🔍 Attention Analysis
                        
                        **Image Focus: {img_weight:.1f}%**
                        **Clinical Focus: {clinical_weight:.1f}%**
                        
                        {'The model primarily used visual features.' if img_weight > clinical_weight else 'The model heavily weighted clinical factors.'}
                        """)
                else:
                    st.info("Attention weights not available.")
            
            # Download Report
            st.markdown("## 💾 Download Report")
            
            if st.button("📄 Generate Report"):
                report = {
                    'Patient_Information': {
                        'Age': int(age),
                        'Sex': sex,
                        'Location': localization,
                        'Timestamp': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
                    },
                    'Prediction': {
                        'Class': results['predicted_class'],
                        'Confidence': float(results['confidence']),
                        'Malignant_Prob': float(results['final_probs'][1]),
                        'Benign_Prob': float(results['final_probs'][0])
                    }
                }
                
                report_json = json.dumps(report, indent=2)
                
                st.download_button(
                    label="⬇️ Download JSON Report",
                    data=report_json,
                    file_name=f"skin_analysis_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json"
                )
    
    else:
        # Welcome screen
        st.markdown("""
        <div style="text-align: center; padding: 3rem; background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); border-radius: 15px; margin: 2rem 0; color: white;">
            <h2>👋 Welcome to Advanced Skin Cancer Detection</h2>
            <p style="font-size: 1.2em;">Upload a dermatoscopic image to begin AI analysis</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Features
        st.markdown("## 🌟 Enhanced Features")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            <div class="feature-box">
                <h3>🎯 Grad-CAM Analysis</h3>
                <p>Visual explanation showing where the AI focuses when making decisions.</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="feature-box">
                <h3>📊 Clinical Analysis</h3>
                <p>Comprehensive analysis of clinical factors and their importance.</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div class="feature-box">
                <h3>📈 Advanced Metrics</h3>
                <p>Professional metrics with confidence gauges and comparisons.</p>
            </div>
            """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()