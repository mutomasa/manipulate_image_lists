"""
Advanced Image Manipulation Application
Streamlit-based web application for comprehensive image processing and manipulation.
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, Any, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# Import custom modules
from image_processors import (
    GeometricProcessor,
    ColorProcessor,
    FilterProcessor,
    MLProcessor
)

# Page configuration
st.set_page_config(
    page_title="Advanced Image Manipulation",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    .operation-card {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 0.5rem 0;
        border: 2px solid transparent;
        transition: all 0.3s ease;
    }
    .operation-card:hover {
        border-color: #667eea;
        transform: translateY(-2px);
    }
    .stButton > button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 5px;
        padding: 0.5rem 1rem;
        font-weight: bold;
        width: 100%;
    }
    .stButton > button:hover {
        background: linear-gradient(90deg, #5a6fd8 0%, #6a4190 100%);
    }
    .image-container {
        text-align: center;
        margin: 1rem 0;
    }
    .parameter-slider {
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


class ImageManipulationApp:
    """Advanced Image Manipulation Application"""
    
    def __init__(self):
        """Initialize the application"""
        self.geometric_processor = GeometricProcessor()
        self.color_processor = ColorProcessor()
        self.filter_processor = FilterProcessor()
        self.ml_processor = MLProcessor()
        
        # Initialize session state
        if 'original_image' not in st.session_state:
            st.session_state.original_image = None
        if 'processed_images' not in st.session_state:
            st.session_state.processed_images = {}
    
    def run(self):
        """Run the application"""
        self._display_header()
        self._display_sidebar()
        self._display_main_content()
    
    def _display_header(self):
        """Display the application header"""
        st.markdown("""
        <div class="main-header">
            <h1>🖼️ Advanced Image Manipulation</h1>
            <p>Comprehensive image processing and manipulation toolkit</p>
        </div>
        """, unsafe_allow_html=True)
    
    def _display_sidebar(self):
        """Display the sidebar with image upload"""
        st.sidebar.title("📁 画像アップロード")
        
        # File uploader
        uploaded_file = st.sidebar.file_uploader(
            "画像ファイルを選択",
            type=['png', 'jpg', 'jpeg', 'bmp', 'tiff', 'webp'],
            help="サポート形式: PNG, JPG, JPEG, BMP, TIFF, WEBP"
        )
        
        if uploaded_file is not None:
            # Load and display image
            image = Image.open(uploaded_file)
            st.session_state.original_image = image
            
            st.sidebar.image(image, caption="アップロードされた画像", use_container_width=True)
            
            # Image information
            st.sidebar.subheader("画像情報")
            st.sidebar.write(f"**サイズ:** {image.size[0]} x {image.size[1]} ピクセル")
            st.sidebar.write(f"**モード:** {image.mode}")
            st.sidebar.write(f"**ファイルサイズ:** {uploaded_file.size / 1024:.1f} KB")
        
        # Sample images
        st.sidebar.subheader("サンプル画像")
        sample_images = {
            "風景": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=300",
            "人物": "https://images.unsplash.com/photo-1507003211169-0a1dd7228f2d?w=300",
            "建物": "https://images.unsplash.com/photo-1449824913935-59a10b8d2000?w=300"
        }
        
        selected_sample = st.sidebar.selectbox("サンプル画像を選択", list(sample_images.keys()))
        
        if st.sidebar.button("サンプル画像を読み込み"):
            import requests
            from io import BytesIO
            
            try:
                response = requests.get(sample_images[selected_sample])
                image = Image.open(BytesIO(response.content))
                st.session_state.original_image = image
                st.sidebar.image(image, caption=f"サンプル画像: {selected_sample}", use_container_width=True)
                st.success("✅ サンプル画像を読み込みました！")
            except Exception as e:
                st.error(f"サンプル画像の読み込みに失敗しました: {str(e)}")
    
    def _display_main_content(self):
        """Display the main content area"""
        if st.session_state.original_image is None:
            st.warning("⚠️ まずサイドバーで画像をアップロードしてください。")
            return
        
        # Create tabs
        tab1, tab2, tab3, tab4 = st.tabs([
            "📐 幾何変換", 
            "🎨 色・明るさ変換", 
            "🧹 ノイズ・フィルタ処理", 
            "🧠 機械学習用前処理"
        ])
        
        with tab1:
            self._display_geometric_tab()
        
        with tab2:
            self._display_color_tab()
        
        with tab3:
            self._display_filter_tab()
        
        with tab4:
            self._display_ml_tab()
    
    def _display_geometric_tab(self):
        """Display geometric transformation tab"""
        st.header("📐 幾何変換")
        
        # Create grid layout
        col1, col2 = st.columns(2)
        
        with col1:
            # Resize
            self._create_operation_card(
                "リサイズ (Resize)",
                "画像のサイズ（幅・高さ）を変更する",
                self._resize_operation,
                {"width": (100, 800, 400), "height": (100, 600, 300)}
            )
            
            # Crop
            self._create_operation_card(
                "クロップ (Crop)",
                "一部分だけ切り出す",
                self._crop_operation,
                {"x": (0, st.session_state.original_image.size[0], 100),
                 "y": (0, st.session_state.original_image.size[1], 100),
                 "width": (50, st.session_state.original_image.size[0]//2, 200),
                 "height": (50, st.session_state.original_image.size[1]//2, 200)}
            )
            
            # Rotate
            self._create_operation_card(
                "回転 (Rotate)",
                "指定角度で画像を回転",
                self._rotate_operation,
                {"angle": (-180, 180, 0)}
            )
            
            # Flip
            self._create_operation_card(
                "フリップ (Flip)",
                "水平方向または垂直方向に反転",
                self._flip_operation,
                {"direction": ["horizontal", "vertical", "both"]}
            )
        
        with col2:
            # Affine Transform
            self._create_operation_card(
                "アフィン変換 (Affine Transform)",
                "平行移動・回転・拡大縮小・せん断を含む線形変換",
                self._affine_operation,
                {"scale_x": (0.5, 2.0, 1.0), "scale_y": (0.5, 2.0, 1.0),
                 "rotation": (-45, 45, 0), "shear": (-30, 30, 0)}
            )
            
            # Perspective Transform
            self._create_operation_card(
                "射影変換 (Perspective Transform)",
                "カメラ視点の変化などに対応できる変換",
                self._perspective_operation,
                {"strength": (0.0, 0.3, 0.1)}
            )
            
            # Trimming
            self._create_operation_card(
                "トリミング (Trimming)",
                "画像の不要な余白や背景を削除",
                self._trimming_operation,
                {"threshold": (0, 255, 128)}
            )
            
            # Padding
            self._create_operation_card(
                "パディング (Padding)",
                "周囲に余白を追加してサイズを合わせる",
                self._padding_operation,
                {"padding": (10, 100, 50), "color": ["white", "black", "gray"]}
            )
    
    def _display_color_tab(self):
        """Display color and brightness transformation tab"""
        st.header("🎨 色・明るさ変換")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Grayscale
            self._create_operation_card(
                "グレースケール変換",
                "白黒画像に変換（RGB → Gray）",
                self._grayscale_operation,
                {}
            )
            
            # Color Space Conversion
            self._create_operation_card(
                "色空間変換 (Color Space Conversion)",
                "RGB ⇄ HSV、LAB、YUV などに変換",
                self._color_space_operation,
                {"color_space": ["HSV", "LAB", "YUV", "YCbCr"]}
            )
            
            # Brightness
            self._create_operation_card(
                "明るさ調整 (Brightness)",
                "画像を明るくしたり暗くしたりする",
                self._brightness_operation,
                {"factor": (0.1, 3.0, 1.0)}
            )
        
        with col2:
            # Contrast and Saturation
            self._create_operation_card(
                "コントラスト・彩度調整",
                "色の鮮やかさや明暗の強さを調整",
                self._contrast_saturation_operation,
                {"contrast": (0.1, 3.0, 1.0), "saturation": (0.0, 3.0, 1.0)}
            )
            
            # Gamma Correction
            self._create_operation_card(
                "ガンマ補正 (Gamma Correction)",
                "明るさの非線形補正。カメラ補正に使われる",
                self._gamma_operation,
                {"gamma": (0.1, 3.0, 1.0)}
            )
            
            # Color Balance
            self._create_operation_card(
                "色バランス調整",
                "RGB各チャンネルのバランスを調整",
                self._color_balance_operation,
                {"red": (0.5, 2.0, 1.0), "green": (0.5, 2.0, 1.0), "blue": (0.5, 2.0, 1.0)}
            )
    
    def _display_filter_tab(self):
        """Display noise and filter processing tab"""
        st.header("🧹 ノイズ・フィルタ処理")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Blur
            self._create_operation_card(
                "平滑化 / ぼかし (Blur)",
                "ガウシアンブラー、平均ブラーなど",
                self._blur_operation,
                {"blur_type": ["gaussian", "average", "median"], "kernel_size": (3, 15, 5)}
            )
            
            # Edge Detection
            self._create_operation_card(
                "エッジ検出 (Edge Detection)",
                "Canny、Sobel、Laplacianなど",
                self._edge_detection_operation,
                {"edge_type": ["canny", "sobel", "laplacian"], "threshold": (50, 200, 100)}
            )
        
        with col2:
            # Denoise
            self._create_operation_card(
                "ノイズリダクション (Denoise)",
                "ノイズを減らす処理。非局所平均など",
                self._denoise_operation,
                {"denoise_type": ["bilateral", "non_local_means", "gaussian"], "strength": (1, 20, 10)}
            )
            
            # Sharpening
            self._create_operation_card(
                "シャープ (Sharpening)",
                "エッジを強調してはっきりさせる",
                self._sharpening_operation,
                {"strength": (0.1, 3.0, 1.0)}
            )
    
    def _display_ml_tab(self):
        """Display machine learning preprocessing tab"""
        st.header("🧠 機械学習用前処理")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Normalization
            self._create_operation_card(
                "ピクセル正規化",
                "0〜1、または -1〜1 に正規化（例：/255.0）",
                self._normalization_operation,
                {"norm_type": ["0-1", "-1-1", "z-score"]}
            )
            
            # Data Augmentation
            self._create_operation_card(
                "Data Augmentation",
                "ランダムなクロップ・回転・色変換などで学習データを増やす",
                self._data_augmentation_operation,
                {"augmentation_type": ["random_crop", "random_rotate", "random_flip", "color_jitter"]}
            )
        
        with col2:
            # Tensor Conversion
            self._create_operation_card(
                "Tensor変換",
                "NumPy → Tensor（PyTorchなどで利用）",
                self._tensor_conversion_operation,
                {"tensor_type": ["torch", "numpy"]}
            )
            
            # Color Jitter
            self._create_operation_card(
                "カラージッタ",
                "ランダムに明度・彩度・コントラストなどを変更",
                self._color_jitter_operation,
                {"brightness": (0.5, 1.5, 1.0), "contrast": (0.5, 1.5, 1.0), "saturation": (0.5, 1.5, 1.0)}
            )
    
    def _create_operation_card(self, title: str, description: str, operation_func, parameters: Dict):
        """Create an operation card with parameters and execute button"""
        st.markdown(f"""
        <div class="operation-card">
            <h4>{title}</h4>
            <p>{description}</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Create parameters
        param_values = {}
        for param_name, param_config in parameters.items():
            if isinstance(param_config, tuple):
                if len(param_config) == 3:
                    min_val, max_val, default_val = param_config
                    param_values[param_name] = st.slider(
                        f"{param_name.replace('_', ' ').title()}:",
                        min_val, max_val, default_val,
                        key=f"{title}_{param_name}"
                    )
            elif isinstance(param_config, list):
                param_values[param_name] = st.selectbox(
                    f"{param_name.replace('_', ' ').title()}:",
                    param_config,
                    key=f"{title}_{param_name}"
                )
        
        # Execute button
        if st.button(f"実行: {title}", key=f"btn_{title}"):
            try:
                result = operation_func(st.session_state.original_image, **param_values)
                if result is not None:
                    st.session_state.processed_images[title] = result
                    
                    # Display result
                    col1, col2 = st.columns(2)
                    with col1:
                        st.subheader("元画像")
                        st.image(st.session_state.original_image, use_container_width=True)
                    with col2:
                        st.subheader("処理結果")
                        st.image(result, use_container_width=True)
                    
                    st.success(f"✅ {title} が完了しました！")
            except Exception as e:
                st.error(f"❌ {title} の処理に失敗しました: {str(e)}")
    
    # Geometric operations
    def _resize_operation(self, image: Image.Image, width: int, height: int) -> Image.Image:
        return self.geometric_processor.resize(image, (width, height))
    
    def _crop_operation(self, image: Image.Image, x: int, y: int, width: int, height: int) -> Image.Image:
        return self.geometric_processor.crop(image, (x, y, width, height))
    
    def _rotate_operation(self, image: Image.Image, angle: float) -> Image.Image:
        return self.geometric_processor.rotate(image, angle)
    
    def _flip_operation(self, image: Image.Image, direction: str) -> Image.Image:
        return self.geometric_processor.flip(image, direction)
    
    def _affine_operation(self, image: Image.Image, scale_x: float, scale_y: float, rotation: float, shear: float) -> Image.Image:
        return self.geometric_processor.affine_transform(image, scale_x, scale_y, rotation, shear)
    
    def _perspective_operation(self, image: Image.Image, strength: float) -> Image.Image:
        return self.geometric_processor.perspective_transform(image, strength)
    
    def _trimming_operation(self, image: Image.Image, threshold: int) -> Image.Image:
        return self.geometric_processor.trimming(image, threshold)
    
    def _padding_operation(self, image: Image.Image, padding: int, color: str) -> Image.Image:
        return self.geometric_processor.padding(image, padding, color)
    
    # Color operations
    def _grayscale_operation(self, image: Image.Image) -> Image.Image:
        return self.color_processor.grayscale(image)
    
    def _color_space_operation(self, image: Image.Image, color_space: str) -> Image.Image:
        return self.color_processor.color_space_conversion(image, color_space)
    
    def _brightness_operation(self, image: Image.Image, factor: float) -> Image.Image:
        return self.color_processor.brightness(image, factor)
    
    def _contrast_saturation_operation(self, image: Image.Image, contrast: float, saturation: float) -> Image.Image:
        return self.color_processor.contrast_saturation(image, contrast, saturation)
    
    def _gamma_operation(self, image: Image.Image, gamma: float) -> Image.Image:
        return self.color_processor.gamma_correction(image, gamma)
    
    def _color_balance_operation(self, image: Image.Image, red: float, green: float, blue: float) -> Image.Image:
        return self.color_processor.color_balance(image, red, green, blue)
    
    # Filter operations
    def _blur_operation(self, image: Image.Image, blur_type: str, kernel_size: int) -> Image.Image:
        return self.filter_processor.blur(image, blur_type, kernel_size)
    
    def _edge_detection_operation(self, image: Image.Image, edge_type: str, threshold: int) -> Image.Image:
        return self.filter_processor.edge_detection(image, edge_type, threshold)
    
    def _denoise_operation(self, image: Image.Image, denoise_type: str, strength: int) -> Image.Image:
        return self.filter_processor.denoise(image, denoise_type, strength)
    
    def _sharpening_operation(self, image: Image.Image, strength: float) -> Image.Image:
        return self.filter_processor.sharpening(image, strength)
    
    # ML operations
    def _normalization_operation(self, image: Image.Image, norm_type: str) -> Image.Image:
        return self.ml_processor.normalization(image, norm_type)
    
    def _data_augmentation_operation(self, image: Image.Image, augmentation_type: str) -> Image.Image:
        return self.ml_processor.data_augmentation(image, augmentation_type)
    
    def _tensor_conversion_operation(self, image: Image.Image, tensor_type: str) -> Image.Image:
        return self.ml_processor.tensor_conversion(image, tensor_type)
    
    def _color_jitter_operation(self, image: Image.Image, brightness: float, contrast: float, saturation: float) -> Image.Image:
        return self.ml_processor.color_jitter(image, brightness, contrast, saturation)


def main():
    """Main function"""
    app = ImageManipulationApp()
    app.run()


if __name__ == "__main__":
    main() 