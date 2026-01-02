"""
Video Feature Extraction for ML Model Training
===============================================

This script extracts comprehensive video features from a folder of videos,
outputting a CSV file that can be used for machine learning model training.

Extracted Features:
------------------
Core Features (you requested):
- motion_score (0-1): Temporal motion intensity
- texture_score (0-1): Spatial texture complexity  
- resolution: Video resolution (width x height)
- complexity_score (0-1): Overall spatial complexity
- source_bpp (bits-per-pixel): Compression density
- source_codec: Original video codec (h264, hevc, av1, etc.)
- fps: Frame rate

Additional ML-Useful Features:
- bit_depth: Color bit depth (8, 10, 12-bit)
- color_space: Color encoding (bt709, bt2020, etc.)
- duration: Video duration in seconds
- total_pixels: Resolution as single value (width * height)
- aspect_ratio: Width/height ratio
- motion_variance: Variation in motion across frames
- edge_density: Amount of edges (detail indicator)
- grain_noise: Film grain/noise level
- scene_change_rate: Frequency of scene changes
- temporal_complexity: Frame-to-frame variation
- spatial_complexity_std: Variation in spatial complexity
- color_complexity: Color histogram complexity
- brightness_mean: Average luminance
- brightness_std: Luminance variation
- contrast: Dynamic range indicator
- saturation_mean: Color saturation level
- high_motion_ratio: Percentage of high-motion frames
- static_ratio: Percentage of static frames
- is_hdr: HDR content indicator
- has_film_grain: Detected film grain
- content_category: Estimated content type

Usage:
    python extract_video_features.py --input_folder videos/ --output features.csv
    
    # With all optional features
    python extract_video_features.py --input_folder videos/ --output features.csv \\
        --max_frames 200 --include_quality_metrics --recursive

Author: AI Assistant
Date: 2025
"""

import os
import sys
import subprocess
import json
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import argparse
import logging
from datetime import datetime
from dataclasses import dataclass, asdict, field
from concurrent.futures import ThreadPoolExecutor, as_completed
import warnings

warnings.filterwarnings('ignore')

# Add src to path for utility imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

# ============================================================================
# LOGGING SETUP
# ============================================================================

def setup_logging(log_file: str = None, verbose: bool = False):
    """Configure logging"""
    log_format = '%(asctime)s - %(levelname)s - %(message)s'
    level = logging.DEBUG if verbose else logging.INFO
    
    handlers = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(level=level, format=log_format, handlers=handlers)
    return logging.getLogger(__name__)

logger = setup_logging()


# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass
class VideoFeatures:
    """Complete video feature set for ML training"""
    
    # Identification
    video_id: str = ""
    video_path: str = ""
    
    # Core Features (user requested)
    motion_score: float = 0.0              # 0-1, temporal motion
    texture_score: float = 0.0             # 0-1, spatial texture
    resolution_width: int = 0              # Width in pixels
    resolution_height: int = 0             # Height in pixels
    resolution: str = ""                   # "WxH" format
    complexity_score: float = 0.0          # 0-1, spatial complexity
    source_bpp: float = 0.0               # Bits per pixel
    source_codec: str = "unknown"          # h264, hevc, av1, etc.
    fps: float = 0.0                       # Frame rate
    
    # Additional Technical Features
    bit_depth: int = 8                     # 8, 10, or 12-bit
    color_space: str = "bt709"             # bt709, bt2020, etc.
    pixel_format: str = "yuv420p"          # Pixel format
    duration: float = 0.0                  # Duration in seconds
    total_frames: int = 0                  # Total frame count
    bitrate_kbps: float = 0.0             # Bitrate in kbps
    file_size_mb: float = 0.0             # File size in MB
    
    # Derived Features (useful for ML)
    total_pixels: int = 0                  # width * height
    aspect_ratio: float = 0.0              # width / height
    pixels_per_second: float = 0.0         # total_pixels * fps
    
    # Motion Analysis Features
    motion_variance: float = 0.0           # Variation in motion
    motion_max: float = 0.0                # Peak motion value
    motion_min: float = 0.0                # Minimum motion value
    high_motion_ratio: float = 0.0         # % frames with high motion (>0.6)
    static_ratio: float = 0.0              # % frames with low motion (<0.2)
    
    # Spatial Analysis Features
    edge_density: float = 0.0              # Amount of edges
    edge_variance: float = 0.0             # Edge variation across frames
    spatial_complexity_std: float = 0.0    # Complexity variation
    
    # Texture & Grain Features
    texture_variance: float = 0.0          # Texture variation
    grain_noise: float = 0.0               # Film grain/noise level
    has_film_grain: bool = False           # Detected film grain
    
    # Color Features
    color_complexity: float = 0.0          # Color histogram complexity
    brightness_mean: float = 0.0           # Average luminance (0-255)
    brightness_std: float = 0.0            # Luminance variation
    contrast: float = 0.0                  # Dynamic range
    saturation_mean: float = 0.0           # Average saturation
    saturation_std: float = 0.0            # Saturation variation
    
    # Temporal Features
    scene_change_rate: float = 0.0         # Scene changes per second
    scene_count: int = 0                   # Total scene changes detected
    temporal_complexity: float = 0.0       # Frame-to-frame variation
    
    # Content Classification
    is_hdr: bool = False                   # HDR content
    is_interlaced: bool = False            # Interlaced content
    has_alpha: bool = False                # Alpha channel present
    content_category: str = "unknown"      # Estimated content type
    
    # Metadata
    extraction_timestamp: str = ""
    extraction_time_seconds: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for CSV export"""
        return asdict(self)


# ============================================================================
# FEATURE EXTRACTION - FFPROBE
# ============================================================================

def extract_ffprobe_features(video_path: str) -> Dict[str, Any]:
    """
    Extract technical video features using ffprobe.
    
    Returns comprehensive metadata about codec, resolution, bitrate, etc.
    """
    features = {}
    
    try:
        cmd = [
            'ffprobe', '-v', 'quiet', '-print_format', 'json',
            '-show_format', '-show_streams', video_path
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        
        if result.returncode != 0:
            logger.warning(f"ffprobe failed for {video_path}")
            return features
        
        probe_data = json.loads(result.stdout)
        
        # Find video stream
        video_stream = None
        for stream in probe_data.get('streams', []):
            if stream.get('codec_type') == 'video':
                video_stream = stream
                break
        
        if not video_stream:
            logger.warning(f"No video stream found in {video_path}")
            return features
        
        format_info = probe_data.get('format', {})
        
        # Basic properties
        features['resolution_width'] = int(video_stream.get('width', 0))
        features['resolution_height'] = int(video_stream.get('height', 0))
        features['resolution'] = f"{features['resolution_width']}x{features['resolution_height']}"
        
        # Frame rate
        frame_rate_str = video_stream.get('r_frame_rate', '0/1')
        if '/' in frame_rate_str:
            num, den = map(float, frame_rate_str.split('/'))
            features['fps'] = num / den if den != 0 else 0
        else:
            features['fps'] = float(frame_rate_str)
        
        # Average frame rate (more reliable for VFR content)
        avg_frame_rate_str = video_stream.get('avg_frame_rate', '0/1')
        if '/' in avg_frame_rate_str:
            num, den = map(float, avg_frame_rate_str.split('/'))
            avg_fps = num / den if den != 0 else features['fps']
            # Use avg fps if significantly different (VFR detection)
            if abs(avg_fps - features['fps']) > 1:
                features['fps'] = avg_fps
        
        # Codec
        features['source_codec'] = video_stream.get('codec_name', 'unknown')
        
        # Bit depth
        features['bit_depth'] = int(video_stream.get('bits_per_raw_sample', 8))
        if features['bit_depth'] == 0:
            # Infer from pixel format
            pix_fmt = video_stream.get('pix_fmt', '')
            if '10' in pix_fmt or '10le' in pix_fmt or '10be' in pix_fmt:
                features['bit_depth'] = 10
            elif '12' in pix_fmt:
                features['bit_depth'] = 12
            else:
                features['bit_depth'] = 8
        
        # Pixel format
        features['pixel_format'] = video_stream.get('pix_fmt', 'unknown')
        
        # Color space
        features['color_space'] = video_stream.get('color_space', 'unknown')
        if features['color_space'] == 'unknown':
            color_primaries = video_stream.get('color_primaries', '')
            if 'bt2020' in color_primaries:
                features['color_space'] = 'bt2020'
            elif 'bt709' in color_primaries:
                features['color_space'] = 'bt709'
        
        # HDR detection
        features['is_hdr'] = (
            'bt2020' in features.get('color_space', '') or
            features['bit_depth'] >= 10 or
            'hdr' in video_stream.get('color_transfer', '').lower() or
            'pq' in video_stream.get('color_transfer', '').lower() or
            'hlg' in video_stream.get('color_transfer', '').lower()
        )
        
        # Interlaced detection
        field_order = video_stream.get('field_order', 'progressive')
        features['is_interlaced'] = field_order not in ['progressive', 'unknown', '']
        
        # Duration
        features['duration'] = float(format_info.get('duration', 0))
        if features['duration'] == 0:
            features['duration'] = float(video_stream.get('duration', 0))
        
        # Frame count
        features['total_frames'] = int(video_stream.get('nb_frames', 0))
        if features['total_frames'] == 0 and features['duration'] > 0 and features['fps'] > 0:
            features['total_frames'] = int(features['duration'] * features['fps'])
        
        # Bitrate
        bitrate_bps = 0
        if video_stream.get('bit_rate'):
            bitrate_bps = int(video_stream['bit_rate'])
        elif format_info.get('bit_rate'):
            bitrate_bps = int(format_info['bit_rate'])
        else:
            # Calculate from file size
            file_size = int(format_info.get('size', 0))
            if file_size > 0 and features['duration'] > 0:
                bitrate_bps = int((file_size * 8) / features['duration'])
        
        features['bitrate_kbps'] = bitrate_bps / 1000
        
        # File size
        features['file_size_mb'] = int(format_info.get('size', 0)) / (1024 * 1024)
        
        # Derived features
        features['total_pixels'] = features['resolution_width'] * features['resolution_height']
        
        if features['resolution_height'] > 0:
            features['aspect_ratio'] = features['resolution_width'] / features['resolution_height']
        
        features['pixels_per_second'] = features['total_pixels'] * features['fps']
        
        # BPP (Bits Per Pixel)
        if features['pixels_per_second'] > 0 and features['bitrate_kbps'] > 0:
            features['source_bpp'] = (features['bitrate_kbps'] * 1000) / features['pixels_per_second']
        
        # Alpha channel detection
        features['has_alpha'] = 'a' in features.get('pixel_format', '').lower()
        
    except subprocess.TimeoutExpired:
        logger.error(f"Timeout extracting ffprobe features from {video_path}")
    except json.JSONDecodeError as e:
        logger.error(f"JSON parse error for {video_path}: {e}")
    except Exception as e:
        logger.error(f"Error extracting ffprobe features from {video_path}: {e}")
    
    return features


# ============================================================================
# FEATURE EXTRACTION - OPENCV ANALYSIS
# ============================================================================

def extract_opencv_features(video_path: str, 
                           max_frames: int = 150,
                           use_middle_section: bool = True) -> Dict[str, Any]:
    """
    Extract motion, texture, and complexity features using OpenCV.
    
    Analyzes sampled frames to compute:
    - Motion scores (optical flow based)
    - Texture scores (edge detection based)
    - Complexity scores (spatial frequency analysis)
    - Color features (brightness, saturation, contrast)
    """
    features = {
        'motion_score': 0.0,
        'texture_score': 0.0,
        'complexity_score': 0.0,
        'motion_variance': 0.0,
        'motion_max': 0.0,
        'motion_min': 0.0,
        'high_motion_ratio': 0.0,
        'static_ratio': 0.0,
        'edge_density': 0.0,
        'edge_variance': 0.0,
        'spatial_complexity_std': 0.0,
        'texture_variance': 0.0,
        'grain_noise': 0.0,
        'has_film_grain': False,
        'color_complexity': 0.0,
        'brightness_mean': 0.0,
        'brightness_std': 0.0,
        'contrast': 0.0,
        'saturation_mean': 0.0,
        'saturation_std': 0.0,
        'temporal_complexity': 0.0,
        'scene_change_rate': 0.0,
        'scene_count': 0,
    }
    
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.warning(f"Cannot open video: {video_path}")
            return features
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        duration = total_frames / fps if fps > 0 else 0
        
        if total_frames < 2:
            cap.release()
            return features
        
        # Determine sampling range
        if use_middle_section and total_frames > max_frames * 2:
            start_frame = int(total_frames * 0.2)
            end_frame = int(total_frames * 0.8)
        else:
            start_frame = min(int(fps), total_frames // 10)
            end_frame = total_frames
        
        effective_frames = end_frame - start_frame
        frame_interval = max(1, effective_frames // max_frames)
        
        # Storage for per-frame metrics
        motion_scores = []
        edge_densities = []
        texture_scores = []
        complexity_scores = []
        brightness_values = []
        saturation_values = []
        frame_diffs = []
        
        prev_gray = None
        prev_hist = None
        scene_changes = 0
        
        # Jump to start frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        
        frame_count = 0
        current_frame = start_frame
        
        while current_frame < end_frame and frame_count < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Convert to grayscale for motion/edge analysis
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Resize for faster processing if large
            if gray.shape[0] > 720:
                scale = 720 / gray.shape[0]
                gray_small = cv2.resize(gray, None, fx=scale, fy=scale)
                frame_small = cv2.resize(frame, None, fx=scale, fy=scale)
            else:
                gray_small = gray
                frame_small = frame
            
            # === Motion Analysis ===
            if prev_gray is not None:
                # Optical flow based motion
                flow = cv2.calcOpticalFlowFarneback(
                    prev_gray, gray_small, None,
                    pyr_scale=0.5, levels=3, winsize=15,
                    iterations=3, poly_n=5, poly_sigma=1.2, flags=0
                )
                magnitude = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
                motion = np.mean(magnitude)
                motion_normalized = min(1.0, motion / 20.0)  # Normalize to 0-1
                motion_scores.append(motion_normalized)
                
                # Frame difference for temporal complexity
                frame_diff = np.mean(np.abs(gray_small.astype(float) - prev_gray.astype(float)))
                frame_diffs.append(frame_diff)
                
                # Scene change detection (histogram comparison)
                hist = cv2.calcHist([gray_small], [0], None, [64], [0, 256])
                hist = cv2.normalize(hist, hist).flatten()
                
                if prev_hist is not None:
                    hist_diff = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
                    if hist_diff > 0.5:  # Threshold for scene change
                        scene_changes += 1
                
                prev_hist = hist
            
            prev_gray = gray_small.copy()
            
            # === Edge/Texture Analysis ===
            edges = cv2.Canny(gray_small, 50, 150)
            edge_density = np.sum(edges > 0) / edges.size
            edge_densities.append(edge_density)
            
            # Laplacian for texture
            laplacian = cv2.Laplacian(gray_small, cv2.CV_64F)
            texture = np.var(laplacian)
            texture_normalized = min(1.0, texture / 2000.0)  # Normalize
            texture_scores.append(texture_normalized)
            
            # === Spatial Complexity ===
            # DCT-based complexity
            gray_float = gray_small.astype(np.float32) / 255.0
            h, w = gray_float.shape
            block_size = 8
            complexity_sum = 0
            block_count = 0
            
            for y in range(0, h - block_size, block_size):
                for x in range(0, w - block_size, block_size):
                    block = gray_float[y:y+block_size, x:x+block_size]
                    dct = cv2.dct(block)
                    # High frequency energy ratio
                    total_energy = np.sum(np.abs(dct))
                    if total_energy > 0:
                        dc_energy = np.abs(dct[0, 0])
                        ac_energy = total_energy - dc_energy
                        complexity_sum += ac_energy / total_energy
                        block_count += 1
            
            if block_count > 0:
                complexity = complexity_sum / block_count
                complexity_scores.append(complexity)
            
            # === Color Analysis ===
            hsv = cv2.cvtColor(frame_small, cv2.COLOR_BGR2HSV)
            brightness_values.append(np.mean(hsv[:, :, 2]))
            saturation_values.append(np.mean(hsv[:, :, 1]))
            
            # Skip frames
            for _ in range(frame_interval - 1):
                cap.read()
                current_frame += 1
            
            current_frame += 1
            frame_count += 1
        
        cap.release()
        
        # === Compute Aggregate Features ===
        if motion_scores:
            features['motion_score'] = np.mean(motion_scores)
            features['motion_variance'] = np.var(motion_scores)
            features['motion_max'] = np.max(motion_scores)
            features['motion_min'] = np.min(motion_scores)
            features['high_motion_ratio'] = np.sum(np.array(motion_scores) > 0.6) / len(motion_scores)
            features['static_ratio'] = np.sum(np.array(motion_scores) < 0.2) / len(motion_scores)
        
        if edge_densities:
            features['edge_density'] = np.mean(edge_densities)
            features['edge_variance'] = np.var(edge_densities)
        
        if texture_scores:
            features['texture_score'] = np.mean(texture_scores)
            features['texture_variance'] = np.var(texture_scores)
        
        if complexity_scores:
            features['complexity_score'] = np.mean(complexity_scores)
            features['spatial_complexity_std'] = np.std(complexity_scores)
        
        if brightness_values:
            features['brightness_mean'] = np.mean(brightness_values)
            features['brightness_std'] = np.std(brightness_values)
            features['contrast'] = np.max(brightness_values) - np.min(brightness_values)
        
        if saturation_values:
            features['saturation_mean'] = np.mean(saturation_values)
            features['saturation_std'] = np.std(saturation_values)
        
        if frame_diffs:
            features['temporal_complexity'] = np.mean(frame_diffs) / 255.0  # Normalize
        
        # Scene change rate
        features['scene_count'] = scene_changes
        if duration > 0:
            features['scene_change_rate'] = scene_changes / duration
        
        # Grain/noise detection (high frequency content in static areas)
        if features['motion_score'] < 0.3 and features['texture_score'] > 0.4:
            features['grain_noise'] = features['texture_score'] - features['motion_score']
            features['has_film_grain'] = features['grain_noise'] > 0.3
        
        # Color complexity (histogram spread)
        features['color_complexity'] = features['saturation_std'] / 128.0 if features['saturation_std'] > 0 else 0
        
    except Exception as e:
        logger.error(f"Error in OpenCV analysis for {video_path}: {e}")
    
    return features


# ============================================================================
# CONTENT CLASSIFICATION
# ============================================================================

def classify_content(features: Dict[str, Any]) -> str:
    """
    Estimate content category based on extracted features.
    
    Categories:
    - animation: Low motion variance, high color saturation
    - sports: High motion, high motion variance
    - film: Medium motion, grain present, cinematic fps
    - news: Talking head, low motion, high edge density (text)
    - gaming: Variable motion, high saturation
    - nature: Medium motion, high complexity
    - static: Very low motion (presentations, etc.)
    """
    motion = features.get('motion_score', 0.5)
    motion_var = features.get('motion_variance', 0.1)
    texture = features.get('texture_score', 0.5)
    saturation = features.get('saturation_mean', 128)
    complexity = features.get('complexity_score', 0.5)
    grain = features.get('grain_noise', 0)
    fps = features.get('fps', 30)
    edge_density = features.get('edge_density', 0.1)
    
    # Classification logic
    if motion < 0.15:
        return "static"
    
    if motion > 0.7 and motion_var > 0.1:
        return "sports"
    
    if saturation > 150 and motion_var < 0.1 and complexity > 0.5:
        return "animation"
    
    if grain > 0.2 and fps in [23.976, 24, 25]:
        return "film"
    
    if motion < 0.3 and edge_density > 0.15:
        return "news"
    
    if saturation > 140 and motion_var > 0.15:
        return "gaming"
    
    if complexity > 0.6 and motion_var > 0.05:
        return "nature"
    
    return "general"


# ============================================================================
# MAIN EXTRACTION FUNCTION
# ============================================================================

def extract_all_features(video_path: str, 
                        max_frames: int = 150,
                        include_quality_metrics: bool = False) -> VideoFeatures:
    """
    Extract all features from a single video.
    
    Args:
        video_path: Path to video file
        max_frames: Maximum frames to analyze
        include_quality_metrics: Include additional quality metrics
    
    Returns:
        VideoFeatures dataclass with all extracted features
    """
    import time
    start_time = time.time()
    
    features = VideoFeatures()
    features.video_id = Path(video_path).stem
    features.video_path = str(video_path)
    features.extraction_timestamp = datetime.now().isoformat()
    
    # Extract ffprobe features
    ffprobe_features = extract_ffprobe_features(video_path)
    for key, value in ffprobe_features.items():
        if hasattr(features, key):
            setattr(features, key, value)
    
    # Extract OpenCV features
    opencv_features = extract_opencv_features(video_path, max_frames)
    for key, value in opencv_features.items():
        if hasattr(features, key):
            setattr(features, key, value)
    
    # Classify content
    all_features = {**ffprobe_features, **opencv_features}
    features.content_category = classify_content(all_features)
    
    features.extraction_time_seconds = time.time() - start_time
    
    return features


# ============================================================================
# BATCH PROCESSING
# ============================================================================

def find_video_files(input_folder: str, recursive: bool = False) -> List[str]:
    """Find all video files in folder"""
    video_extensions = {'.mp4', '.mkv', '.mov', '.avi', '.flv', '.wmv', 
                       '.webm', '.m4v', '.y4m', '.ts', '.mts', '.m2ts'}
    
    video_files = []
    
    if recursive:
        for root, dirs, files in os.walk(input_folder):
            for file in files:
                if Path(file).suffix.lower() in video_extensions:
                    video_files.append(os.path.join(root, file))
    else:
        for file in os.listdir(input_folder):
            if Path(file).suffix.lower() in video_extensions:
                video_files.append(os.path.join(input_folder, file))
    
    return sorted(video_files)


def extract_features_batch(input_folder: str,
                          output_csv: str,
                          max_frames: int = 150,
                          recursive: bool = False,
                          num_workers: int = 1,
                          skip_existing: bool = True,
                          include_quality_metrics: bool = False,
                          save_interval: int = 10) -> pd.DataFrame:
    """
    Extract features from all videos in a folder.
    
    Automatically resumes from previous runs by loading existing results from output CSV.
    
    Args:
        input_folder: Folder containing videos
        output_csv: Output CSV path
        max_frames: Max frames to analyze per video
        recursive: Search subfolders
        num_workers: Parallel workers (1 = sequential, 0 = auto-detect CPU cores)
        skip_existing: Resume from existing CSV (default: True - automatically resume)
        include_quality_metrics: Include additional quality metrics
        save_interval: Save results every N videos (default: 10)
    
    Returns:
        DataFrame with all extracted features
    """
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor, as_completed
    
    logger.info("=" * 70)
    logger.info("VIDEO FEATURE EXTRACTION")
    logger.info("=" * 70)
    logger.info(f"Input folder: {input_folder}")
    logger.info(f"Output CSV: {output_csv}")
    logger.info(f"Max frames per video: {max_frames}")
    logger.info(f"Save interval: every {save_interval} videos")
    
    # Auto-detect CPU cores if num_workers is 0
    if num_workers == 0:
        num_workers = max(1, multiprocessing.cpu_count() - 1)  # Leave 1 core free
    
    logger.info(f"Using {num_workers} worker(s)")
    
    # Find videos
    video_files = find_video_files(input_folder, recursive)
    
    if not video_files:
        logger.error(f"No video files found in {input_folder}")
        return pd.DataFrame()
    
    logger.info(f"Found {len(video_files)} video files")
    
    # Load existing results
    existing_ids = set()
    results = []
    
    if skip_existing and os.path.exists(output_csv):
        try:
            existing_df = pd.read_csv(output_csv)
            existing_ids = set(existing_df['video_id'].unique())
            results = existing_df.to_dict('records')
            logger.info(f"Loaded {len(existing_ids)} existing entries")
        except Exception as e:
            logger.warning(f"Could not load existing CSV: {e}")
    
    # Filter videos to process
    videos_to_process = []
    for video_path in video_files:
        video_id = Path(video_path).stem
        if skip_existing and video_id in existing_ids:
            continue
        videos_to_process.append(video_path)
    
    logger.info(f"Videos to process: {len(videos_to_process)}")
    
    if len(videos_to_process) == 0:
        logger.info("No new videos to process")
        return pd.DataFrame(results) if results else pd.DataFrame()
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_csv) or '.', exist_ok=True)
    
    # Process videos
    if num_workers == 1:
        # Sequential processing
        for idx, video_path in enumerate(videos_to_process, 1):
            video_name = Path(video_path).name
            logger.info(f"[{idx}/{len(videos_to_process)}] Processing: {video_name}")
            
            try:
                features = extract_all_features(
                    video_path, 
                    max_frames=max_frames,
                    include_quality_metrics=include_quality_metrics
                )
                
                results.append(features.to_dict())
                
                logger.info(
                    f"  ✅ motion={features.motion_score:.3f}, "
                    f"texture={features.texture_score:.3f}, "
                    f"complexity={features.complexity_score:.3f}, "
                    f"bpp={features.source_bpp:.4f}, "
                    f"codec={features.source_codec}, "
                    f"category={features.content_category}"
                )
                logger.info(
                    f"     motion_var={features.motion_variance:.4f}, "
                    f"static_ratio={features.static_ratio:.3f}, "
                    f"high_motion={features.high_motion_ratio:.3f}, "
                    f"edge_density={features.edge_density:.4f}"
                )
                logger.info(
                    f"     brightness={features.brightness_mean:.1f}, "
                    f"saturation={features.saturation_mean:.1f}, "
                    f"contrast={features.contrast:.1f}, "
                    f"scenes={features.scene_count}, "
                    f"grain={features.grain_noise:.3f}"
                )
                
                # Save periodically
                if idx % save_interval == 0:
                    df = pd.DataFrame(results)
                    df.to_csv(output_csv, index=False)
                    logger.info(f"  💾 Saved {len(results)} results")
                    
            except Exception as e:
                logger.error(f"  ❌ Failed: {e}")
                continue
    else:
        # Parallel processing
        logger.info(f"🚀 Starting parallel processing with {num_workers} workers...")
        
        completed = 0
        failed = 0
        
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            # Submit all tasks
            future_to_video = {
                executor.submit(
                    extract_all_features, 
                    video_path, 
                    max_frames, 
                    include_quality_metrics
                ): video_path 
                for video_path in videos_to_process
            }
            
            # Process completed tasks
            for future in as_completed(future_to_video):
                video_path = future_to_video[future]
                video_name = Path(video_path).name
                completed += 1
                
                try:
                    features = future.result()
                    results.append(features.to_dict())
                    
                    logger.info(
                        f"[{completed}/{len(videos_to_process)}] ✅ {video_name}: "
                        f"motion={features.motion_score:.3f}, "
                        f"texture={features.texture_score:.3f}, "
                        f"complexity={features.complexity_score:.3f}, "
                        f"category={features.content_category}"
                    )
                    
                    # Save periodically
                    if completed % save_interval == 0:
                        df = pd.DataFrame(results)
                        df.to_csv(output_csv, index=False)
                        logger.info(f"  💾 Saved {len(results)} results")
                        
                except Exception as e:
                    failed += 1
                    logger.error(f"[{completed}/{len(videos_to_process)}] ❌ {video_name}: {e}")
        
        logger.info(f"\nParallel processing complete: {completed - failed} succeeded, {failed} failed")
    
    # Final save
    df = pd.DataFrame(results)
    
    if len(df) > 0:
        df.to_csv(output_csv, index=False)
        logger.info(f"\n✅ Saved {len(df)} total results to {output_csv}")
    
    # Summary statistics
    if len(df) > 0:
        logger.info("\n" + "=" * 70)
        logger.info("EXTRACTION SUMMARY")
        logger.info("=" * 70)
        
        logger.info(f"\nTotal videos: {len(df)}")
        
        logger.info("\nFeature Statistics:")
        for col in ['motion_score', 'texture_score', 'complexity_score', 'source_bpp', 'fps']:
            if col in df.columns:
                logger.info(f"  {col}: min={df[col].min():.4f}, max={df[col].max():.4f}, mean={df[col].mean():.4f}")
        
        logger.info(f"\nCodecs: {df['source_codec'].value_counts().to_dict()}")
        logger.info(f"Content Categories: {df['content_category'].value_counts().to_dict()}")
        
        logger.info("=" * 70)
    
    return df


# ============================================================================
# COMMAND LINE INTERFACE
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Extract comprehensive video features for ML training',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Basic extraction:
    python extract_video_features.py --input_folder videos/ --output features.csv
  
  With more frames analyzed:
    python extract_video_features.py --input_folder videos/ --output features.csv --max_frames 200
  
  Recursive search with skip existing:
    python extract_video_features.py --input_folder videos/ --output features.csv --recursive --skip_existing
        """
    )
    
    parser.add_argument(
        '--input_folder', '-i',
        type=str,
        default='task_videos/',
        help='Folder containing source videos'
    )
    
    parser.add_argument(
        '--output', '-o',
        type=str,
        default='data/video_features.csv',
        help='Output CSV file path (default: data/video_features.csv)'
    )
    
    parser.add_argument(
        '--max_frames',
        type=int,
        default=150,
        help='Maximum frames to analyze per video (default: 150)'
    )
    
    parser.add_argument(
        '--recursive', '-r',
        action='store_true',
        help='Search subfolders recursively'
    )
    
    parser.add_argument(
        '--skip_existing',
        action='store_true',
        default=True,
        help='Resume from existing CSV (default: True - automatically resume)'
    )
    
    parser.add_argument(
        '--reprocess_all',
        action='store_true',
        help='Reprocess all videos (disable auto-resume)'
    )
    
    parser.add_argument(
        '--workers', '-w',
        type=int,
        default=0,
        help='Number of parallel workers (default: 1, use 0 for auto-detect CPU cores)'
    )
    
    parser.add_argument(
        '--include_quality_metrics',
        action='store_true',
        help='Include additional quality metrics (slower)'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose logging'
    )
    
    parser.add_argument(
        '--log_file',
        type=str,
        help='Optional log file path'
    )
    
    parser.add_argument(
        '--save_interval',
        type=int,
        default=10,
        help='Save results every N videos (default: 10)'
    )
    
    args = parser.parse_args()
    
    # Setup logging
    global logger
    logger = setup_logging(args.log_file, args.verbose)
    
    # Validate input
    if not os.path.isdir(args.input_folder):
        logger.error(f"Input folder not found: {args.input_folder}")
        return 1
    
    # Run extraction
    df = extract_features_batch(
        input_folder=args.input_folder,
        output_csv=args.output,
        max_frames=args.max_frames,
        recursive=args.recursive,
        num_workers=args.workers,
        skip_existing=not args.reprocess_all,
        include_quality_metrics=args.include_quality_metrics,
        save_interval=args.save_interval
    )
    
    if len(df) == 0:
        logger.error("No features extracted")
        return 1
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
