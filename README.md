# Advanced Image Manipulation Application

高度な画像処理・変換アプリケーション。Streamlitを使用した包括的な画像操作ツールキットです。

## 🚀 プロジェクト概要

このアプリケーションは、画像処理の様々な操作をカテゴリ別に整理し、直感的なインターフェースで実行できるWebアプリケーションです。幾何変換、色変換、フィルタ処理、機械学習用前処理など、幅広い画像処理機能を提供します。

## 📋 目次

- [機能](#機能)
- [カテゴリ別操作一覧](#カテゴリ別操作一覧)
- [ファイル構成](#ファイル構成)
- [インストール](#インストール)
- [使用方法](#使用方法)
- [技術仕様](#技術仕様)
- [ライブラリ](#ライブラリ)
- [トラブルシューティング](#トラブルシューティング)
- [貢献](#貢献)
- [ライセンス](#ライセンス)

## 機能

### 🎯 **主要機能**
- **4つのカテゴリ**: 幾何変換、色・明るさ変換、ノイズ・フィルタ処理、機械学習用前処理
- **格子状レイアウト**: 操作ボタンを格子状に配置し、直感的な操作
- **リアルタイム表示**: 処理結果をボタンの上に即座に表示
- **パラメータ調整**: 各操作の詳細なパラメータをスライダーで調整
- **サンプル画像**: 事前に用意されたサンプル画像でテスト可能

### 🖼️ **画像サポート**
- **対応形式**: PNG, JPG, JPEG, BMP, TIFF, WEBP
- **サイズ制限**: 最大4096x4096ピクセル
- **カラー対応**: RGB, グレースケール, アルファチャンネル

## カテゴリ別操作一覧

### 📐 **幾何変換**

| 操作名 | 説明 | パラメータ |
|--------|------|------------|
| **リサイズ (Resize)** | 画像のサイズ（幅・高さ）を変更する | 幅, 高さ |
| **クロップ (Crop)** | 一部分だけ切り出す | X座標, Y座標, 幅, 高さ |
| **回転 (Rotate)** | 指定角度で画像を回転 | 角度 (-180°〜180°) |
| **フリップ (Flip)** | 水平方向または垂直方向に反転 | 方向 (水平/垂直/両方) |
| **アフィン変換 (Affine Transform)** | 平行移動・回転・拡大縮小・せん断を含む線形変換 | スケールX/Y, 回転, せん断 |
| **射影変換 (Perspective Transform)** | カメラ視点の変化などに対応できる変換 | 強度 |
| **トリミング (Trimming)** | 画像の不要な余白や背景を削除 | 閾値 |
| **パディング (Padding)** | 周囲に余白を追加してサイズを合わせる | パディング量, 色 |

### 🎨 **色・明るさ変換**

| 操作名 | 説明 | パラメータ |
|--------|------|------------|
| **グレースケール変換** | 白黒画像に変換（RGB → Gray） | - |
| **色空間変換 (Color Space Conversion)** | RGB ⇄ HSV、LAB、YUV などに変換 | 色空間 |
| **明るさ調整 (Brightness)** | 画像を明るくしたり暗くしたりする | 係数 |
| **コントラスト・彩度調整** | 色の鮮やかさや明暗の強さを調整 | コントラスト, 彩度 |
| **ガンマ補正 (Gamma Correction)** | 明るさの非線形補正。カメラ補正に使われる | ガンマ値 |
| **色バランス調整** | RGB各チャンネルのバランスを調整 | 赤, 緑, 青 |

### 🧹 **ノイズ・フィルタ処理**

| 操作名 | 説明 | パラメータ |
|--------|------|------------|
| **平滑化 / ぼかし (Blur)** | ガウシアンブラー、平均ブラーなど | ブラータイプ, カーネルサイズ |
| **エッジ検出 (Edge Detection)** | Canny、Sobel、Laplacianなど | エッジタイプ, 閾値 |
| **ノイズリダクション (Denoise)** | ノイズを減らす処理。非局所平均など | デノイズタイプ, 強度 |
| **シャープ (Sharpening)** | エッジを強調してはっきりさせる | 強度 |

### 🧠 **機械学習用前処理**

| 操作名 | 説明 | パラメータ |
|--------|------|------------|
| **ピクセル正規化** | 0〜1、または -1〜1 に正規化（例：/255.0） | 正規化タイプ |
| **Data Augmentation** | ランダムなクロップ・回転・色変換などで学習データを増やす | 拡張タイプ |
| **Tensor変換** | NumPy → Tensor（PyTorchなどで利用） | テンソルタイプ |
| **カラージッタ** | ランダムに明度・彩度・コントラストなどを変更 | 明度, コントラスト, 彩度 |

## ファイル構成

```
manupulate_image_lists/
├── app.py                    # メインStreamlitアプリケーション
├── image_processors.py       # 画像処理モジュール
├── pyproject.toml           # プロジェクト設定
├── README.md                # プロジェクトドキュメント
└── .venv/                   # 仮想環境
```

### 📄 ファイル詳細説明

#### `app.py` - メインアプリケーション
- **役割**: Streamlit Webアプリケーションのメインエントリーポイント
- **機能**:
  - ユーザーインターフェースの構築
  - タブベースのナビゲーション
  - 格子状レイアウトの実装
  - 操作カードの生成と管理

#### `image_processors.py` - 画像処理モジュール
- **役割**: 各カテゴリの画像処理を担当
- **主要クラス**:
  - `GeometricProcessor`: 幾何変換処理
  - `ColorProcessor`: 色・明るさ変換処理
  - `FilterProcessor`: ノイズ・フィルタ処理
  - `MLProcessor`: 機械学習用前処理

## インストール

### Prerequisites
- Python 3.8.1 or higher
- uv package manager (recommended)

### Setup
```bash
# Clone the repository
git clone <repository-url>
cd manupulate_image_lists

# Install dependencies using uv
uv sync

# Activate virtual environment
source .venv/bin/activate

# Run the application
uv run streamlit run app.py
```

### Alternative Installation
```bash
# Using pip
pip install -e .

# Run the application
streamlit run app.py
```

## 使用方法

### 1. 画像アップロード
- **ファイルアップロード**: サイドバーからローカル画像ファイルをアップロード
- **サンプル画像**: 事前に用意されたサンプル画像（風景、人物、建物）を使用

### 2. カテゴリ選択
4つのタブから操作カテゴリを選択：
- **📐 幾何変換**: サイズ変更、回転、反転など
- **🎨 色・明るさ変換**: 色調整、明度変更など
- **🧹 ノイズ・フィルタ処理**: ぼかし、エッジ検出など
- **🧠 機械学習用前処理**: 正規化、データ拡張など

### 3. 操作実行
- **パラメータ調整**: スライダーやセレクトボックスでパラメータを設定
- **実行ボタン**: 「実行: [操作名]」ボタンをクリック
- **結果表示**: 元画像と処理結果を並べて表示

### 4. 結果確認
- **比較表示**: 元画像と処理結果を2列で表示
- **成功メッセージ**: 処理完了時に確認メッセージを表示
- **エラーハンドリング**: 処理失敗時にエラーメッセージを表示

## 技術仕様

### 🏗️ **アーキテクチャ**
- **フロントエンド**: Streamlit
- **画像処理**: OpenCV, PIL/Pillow
- **数値計算**: NumPy
- **機械学習**: PyTorch, torchvision
- **可視化**: Matplotlib, Plotly

### 🔧 **処理フロー**
1. **画像読み込み**: PIL/Pillowで画像を読み込み
2. **パラメータ設定**: ユーザーがパラメータを調整
3. **処理実行**: 対応するプロセッサークラスで処理
4. **結果表示**: 処理結果をPIL Imageとして返却
5. **UI更新**: Streamlitで結果を表示

### 📊 **パフォーマンス**
- **処理速度**: 画像サイズに依存（通常1-5秒）
- **メモリ使用量**: 画像サイズ × 3チャンネル × 4バイト
- **対応解像度**: 最大4096x4096ピクセル

## ライブラリ

### 🧰 **主要ライブラリ**

| ライブラリ名 | バージョン | 主な用途・特徴 |
|-------------|------------|----------------|
| **OpenCV (cv2)** | >=4.8.0 | 幾何変換・フィルタ・色変換など網羅的に対応 |
| **PIL / Pillow** | >=9.0.0 | Python標準的な画像操作ライブラリ |
| **torchvision.transforms** | >=0.15.0 | PyTorch向けの画像前処理・変換機能 |
| **albumentations** | >=1.3.0 | 高性能なデータ拡張ライブラリ |
| **imgaug** | >=0.4.0 | データ拡張に特化（機械学習向け） |
| **scikit-image** | >=0.21.0 | 分析や視覚処理向けの画像処理関数群 |

### 📦 **依存関係**
```toml
dependencies = [
    "streamlit>=1.28.0",
    "opencv-python>=4.8.0",
    "Pillow>=9.0.0",
    "numpy>=1.24.0",
    "matplotlib>=3.7.0",
    "seaborn>=0.12.0",
    "plotly>=5.15.0",
    "scikit-image>=0.21.0",
    "albumentations>=1.3.0",
    "imgaug>=0.4.0",
    "torch>=2.0.0",
    "torchvision>=0.15.0",
    "psutil>=5.9.0",
]
```

## トラブルシューティング

### Common Issues

#### 画像読み込みエラー
- **対応形式の確認**: PNG, JPG, JPEG, BMP, TIFF, WEBPのみ対応
- **ファイルサイズの確認**: 大きなファイルは処理に時間がかかる場合があります
- **権限の確認**: ファイルの読み取り権限を確認してください

#### 処理エラー
- **メモリ不足**: 大きな画像の場合は、リサイズしてから処理してください
- **パラメータ範囲**: スライダーの範囲内でパラメータを設定してください
- **画像モード**: 一部の処理はRGBモードを要求します

#### パフォーマンス問題
- **画像サイズの最適化**: 処理前にリサイズすることを推奨
- **GPU使用**: PyTorch処理でGPUが利用可能な場合は自動使用
- **メモリ監視**: 大きな画像を連続処理する場合はメモリ使用量に注意

### Performance Tips
- 大きな画像は事前にリサイズ
- 連続処理時はメモリ使用量を監視
- GPU利用可能時は自動的に高速化
- 不要な処理は避けて効率的に実行

## 貢献

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

### 開発ガイドライン
- **コードスタイル**: Black, flake8準拠
- **型ヒント**: 全関数に型ヒントを追加
- **ドキュメント**: 関数とクラスにdocstringを追加
- **テスト**: 新機能にはテストを追加

## ライセンス

This project is licensed under the MIT License - see the LICENSE file for details.

## 参考文献

- [OpenCV Documentation](https://docs.opencv.org/)
- [Pillow Documentation](https://pillow.readthedocs.io/)
- [PyTorch Documentation](https://pytorch.org/docs/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Albumentations Documentation](https://albumentations.ai/docs/)

## Acknowledgments

- [OpenCV](https://opencv.org/) for comprehensive computer vision library
- [Pillow](https://python-pillow.org/) for image processing capabilities
- [PyTorch](https://pytorch.org/) for deep learning framework
- [Streamlit](https://streamlit.io/) for web application framework
- [Albumentations](https://albumentations.ai/) for data augmentation library 