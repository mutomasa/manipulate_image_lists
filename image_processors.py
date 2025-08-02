"""
Image Processing Modules
Comprehensive image processing and manipulation classes.
"""

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps, ImageTransform
import torch
import torchvision.transforms as transforms
from typing import Tuple, Optional, Union
import random
import math


class GeometricProcessor:
    """Geometric transformation processor"""
    
    def resize(self, image: Image.Image, size: Tuple[int, int]) -> Image.Image:
        """Resize image to specified size"""
        return image.resize(size, Image.Resampling.LANCZOS)
    
    def crop(self, image: Image.Image, bbox: Tuple[int, int, int, int]) -> Image.Image:
        """Crop image using bounding box (x, y, width, height)"""
        x, y, width, height = bbox
        return image.crop((x, y, x + width, y + height))
    
    def rotate(self, image: Image.Image, angle: float) -> Image.Image:
        """Rotate image by specified angle"""
        return image.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)
    
    def flip(self, image: Image.Image, direction: str) -> Image.Image:
        """Flip image horizontally, vertically, or both"""
        if direction == "horizontal":
            return image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        elif direction == "vertical":
            return image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        elif direction == "both":
            return image.transpose(Image.Transpose.FLIP_LEFT_RIGHT).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        return image
    
    def affine_transform(self, image: Image.Image, scale_x: float, scale_y: float, 
                        rotation: float, shear: float) -> Image.Image:
        """Apply affine transformation"""
        # Convert to numpy for OpenCV processing
        img_array = np.array(image)
        
        # Get image dimensions
        height, width = img_array.shape[:2]
        center = (width // 2, height // 2)
        
        # Create transformation matrix
        matrix = cv2.getRotationMatrix2D(center, rotation, 1.0)
        
        # Apply scaling
        matrix[0, 0] *= scale_x
        matrix[1, 1] *= scale_y
        
        # Apply shear
        matrix[0, 1] += shear * 0.01
        matrix[1, 0] += shear * 0.01
        
        # Apply transformation
        transformed = cv2.warpAffine(img_array, matrix, (width, height))
        
        return Image.fromarray(transformed)
    
    def perspective_transform(self, image: Image.Image, strength: float) -> Image.Image:
        """Apply perspective transformation"""
        img_array = np.array(image)
        height, width = img_array.shape[:2]
        
        # Define source points (original corners)
        src_points = np.float32([
            [0, 0],
            [width, 0],
            [width, height],
            [0, height]
        ])
        
        # Define destination points (perspective transformation)
        offset = int(min(width, height) * strength)
        dst_points = np.float32([
            [offset, offset],
            [width - offset, offset],
            [width - offset, height - offset],
            [offset, height - offset]
        ])
        
        # Calculate perspective transform matrix
        matrix = cv2.getPerspectiveTransform(src_points, dst_points)
        
        # Apply transformation
        transformed = cv2.warpPerspective(img_array, matrix, (width, height))
        
        return Image.fromarray(transformed)
    
    def trimming(self, image: Image.Image, threshold: int) -> Image.Image:
        """Remove unnecessary margins and background"""
        # Convert to grayscale for processing
        gray = image.convert('L')
        gray_array = np.array(gray)
        
        # Find non-zero pixels
        coords = cv2.findNonZero(gray_array)
        x, y, w, h = cv2.boundingRect(coords)
        
        # Crop the image
        return image.crop((x, y, x + w, y + h))
    
    def padding(self, image: Image.Image, padding: int, color: str) -> Image.Image:
        """Add padding around the image"""
        # Convert color string to RGB values
        color_map = {
            "white": (255, 255, 255),
            "black": (0, 0, 0),
            "gray": (128, 128, 128)
        }
        bg_color = color_map.get(color, (255, 255, 255))
        
        # Create new image with padding
        new_size = (image.size[0] + 2 * padding, image.size[1] + 2 * padding)
        new_image = Image.new(image.mode, new_size, bg_color)
        new_image.paste(image, (padding, padding))
        
        return new_image


class ColorProcessor:
    """Color and brightness transformation processor"""
    
    def grayscale(self, image: Image.Image) -> Image.Image:
        """Convert image to grayscale"""
        return image.convert('L')
    
    def color_space_conversion(self, image: Image.Image, color_space: str) -> Image.Image:
        """Convert between different color spaces"""
        img_array = np.array(image)
        
        if color_space == "HSV":
            converted = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
        elif color_space == "LAB":
            converted = cv2.cvtColor(img_array, cv2.COLOR_RGB2LAB)
        elif color_space == "YUV":
            converted = cv2.cvtColor(img_array, cv2.COLOR_RGB2YUV)
        elif color_space == "YCbCr":
            converted = cv2.cvtColor(img_array, cv2.COLOR_RGB2YCrCb)
        else:
            return image
        
        # Normalize for display
        converted = cv2.normalize(converted, None, 0, 255, cv2.NORM_MINMAX)
        return Image.fromarray(converted.astype(np.uint8))
    
    def brightness(self, image: Image.Image, factor: float) -> Image.Image:
        """Adjust image brightness"""
        enhancer = ImageEnhance.Brightness(image)
        return enhancer.enhance(factor)
    
    def contrast_saturation(self, image: Image.Image, contrast: float, saturation: float) -> Image.Image:
        """Adjust contrast and saturation"""
        # Apply contrast
        contrast_enhancer = ImageEnhance.Contrast(image)
        result = contrast_enhancer.enhance(contrast)
        
        # Apply saturation
        saturation_enhancer = ImageEnhance.Color(result)
        result = saturation_enhancer.enhance(saturation)
        
        return result
    
    def gamma_correction(self, image: Image.Image, gamma: float) -> Image.Image:
        """Apply gamma correction"""
        img_array = np.array(image, dtype=np.float32)
        
        # Apply gamma correction
        corrected = np.power(img_array / 255.0, gamma) * 255.0
        corrected = np.clip(corrected, 0, 255).astype(np.uint8)
        
        return Image.fromarray(corrected)
    
    def color_balance(self, image: Image.Image, red: float, green: float, blue: float) -> Image.Image:
        """Adjust RGB color balance"""
        img_array = np.array(image, dtype=np.float32)
        
        # Apply color balance
        img_array[:, :, 0] *= red
        img_array[:, :, 1] *= green
        img_array[:, :, 2] *= blue
        
        # Clip values
        img_array = np.clip(img_array, 0, 255).astype(np.uint8)
        
        return Image.fromarray(img_array)


class FilterProcessor:
    """Noise and filter processing"""
    
    def blur(self, image: Image.Image, blur_type: str, kernel_size: int) -> Image.Image:
        """Apply different types of blur"""
        img_array = np.array(image)
        
        if blur_type == "gaussian":
            blurred = cv2.GaussianBlur(img_array, (kernel_size, kernel_size), 0)
        elif blur_type == "average":
            blurred = cv2.blur(img_array, (kernel_size, kernel_size))
        elif blur_type == "median":
            blurred = cv2.medianBlur(img_array, kernel_size)
        else:
            return image
        
        return Image.fromarray(blurred)
    
    def edge_detection(self, image: Image.Image, edge_type: str, threshold: int) -> Image.Image:
        """Apply edge detection"""
        # Convert to grayscale
        gray = image.convert('L')
        gray_array = np.array(gray)
        
        if edge_type == "canny":
            edges = cv2.Canny(gray_array, threshold, threshold * 2)
        elif edge_type == "sobel":
            sobel_x = cv2.Sobel(gray_array, cv2.CV_64F, 1, 0, ksize=3)
            sobel_y = cv2.Sobel(gray_array, cv2.CV_64F, 0, 1, ksize=3)
            edges = np.sqrt(sobel_x**2 + sobel_y**2)
            edges = np.uint8(edges)
        elif edge_type == "laplacian":
            edges = cv2.Laplacian(gray_array, cv2.CV_64F)
            edges = np.uint8(np.absolute(edges))
        else:
            return image
        
        return Image.fromarray(edges)
    
    def denoise(self, image: Image.Image, denoise_type: str, strength: int) -> Image.Image:
        """Apply denoising"""
        img_array = np.array(image)
        
        if denoise_type == "bilateral":
            denoised = cv2.bilateralFilter(img_array, strength, 75, 75)
        elif denoise_type == "non_local_means":
            denoised = cv2.fastNlMeansDenoisingColored(img_array, None, strength, strength, 7, 21)
        elif denoise_type == "gaussian":
            denoised = cv2.GaussianBlur(img_array, (strength, strength), 0)
        else:
            return image
        
        return Image.fromarray(denoised)
    
    def sharpening(self, image: Image.Image, strength: float) -> Image.Image:
        """Apply sharpening filter"""
        # Create sharpening kernel
        kernel = np.array([[-1, -1, -1],
                          [-1,  9, -1],
                          [-1, -1, -1]]) * strength
        
        img_array = np.array(image)
        sharpened = cv2.filter2D(img_array, -1, kernel)
        sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)
        
        return Image.fromarray(sharpened)


class MLProcessor:
    """Machine learning preprocessing processor"""
    
    def normalization(self, image: Image.Image, norm_type: str) -> Image.Image:
        """Apply normalization for machine learning"""
        img_array = np.array(image, dtype=np.float32)
        
        if norm_type == "0-1":
            normalized = img_array / 255.0
        elif norm_type == "-1-1":
            normalized = (img_array / 255.0) * 2 - 1
        elif norm_type == "z-score":
            mean = np.mean(img_array)
            std = np.std(img_array)
            normalized = (img_array - mean) / std
        else:
            return image
        
        # Convert back to uint8 for display
        normalized = np.clip(normalized * 255, 0, 255).astype(np.uint8)
        return Image.fromarray(normalized)
    
    def data_augmentation(self, image: Image.Image, augmentation_type: str) -> Image.Image:
        """Apply data augmentation techniques"""
        if augmentation_type == "random_crop":
            # Random crop
            width, height = image.size
            crop_size = min(width, height) // 2
            left = random.randint(0, width - crop_size)
            top = random.randint(0, height - crop_size)
            return image.crop((left, top, left + crop_size, top + crop_size))
        
        elif augmentation_type == "random_rotate":
            # Random rotation
            angle = random.uniform(-30, 30)
            return image.rotate(angle, expand=True)
        
        elif augmentation_type == "random_flip":
            # Random flip
            if random.random() > 0.5:
                return image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            else:
                return image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        
        elif augmentation_type == "color_jitter":
            # Random color jitter
            factor = random.uniform(0.5, 1.5)
            enhancer = ImageEnhance.Color(image)
            return enhancer.enhance(factor)
        
        return image
    
    def tensor_conversion(self, image: Image.Image, tensor_type: str) -> Image.Image:
        """Convert to tensor format and back for display"""
        if tensor_type == "torch":
            # Convert to PyTorch tensor
            transform = transforms.ToTensor()
            tensor = transform(image)
            
            # Convert back to PIL for display
            transform_back = transforms.ToPILImage()
            return transform_back(tensor)
        
        elif tensor_type == "numpy":
            # Convert to numpy array and back
            array = np.array(image)
            return Image.fromarray(array)
        
        return image
    
    def color_jitter(self, image: Image.Image, brightness: float, contrast: float, saturation: float) -> Image.Image:
        """Apply color jittering"""
        # Apply brightness
        brightness_enhancer = ImageEnhance.Brightness(image)
        result = brightness_enhancer.enhance(brightness)
        
        # Apply contrast
        contrast_enhancer = ImageEnhance.Contrast(result)
        result = contrast_enhancer.enhance(contrast)
        
        # Apply saturation
        saturation_enhancer = ImageEnhance.Color(result)
        result = saturation_enhancer.enhance(saturation)
        
        return result 