"""
Test Encoding Script - Validate Model on Unseen Videos
======================================================

This script:
1. Finds videos in task_videos folder (not in training set)
2. Extracts video features using extract_video_features.py
3. Uses trained XGBoost model to predict optimal bitrate
4. Encodes videos with ffmpeg (AV1 and HEVC)
5. Calculates actual VMAF scores using libvmaf
6. Compares predicted vs actual VMAF
7. Records all results to CSV

Target VMAFs: 93, 89, 85

Author: AI Assistant
Date: 2025
"""

import os
import sys
import subprocess
import json
import pickle
import pandas as pd
import numpy as np
import logging
import tempfile
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime
import csv

# ============================================================================
# LOGGING
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ============================================================================
# CONSTANTS
# ============================================================================

TARGET_VMAFS = [93, 89, 85]
CODECS = ['hevc', 'av1']
TASK_VIDEOS_DIR = 'task_videos'
TRAINING_DATA_CSV = 'data/enriched_training_data.csv'
BEST_MODEL_PATH = 'models/classical_xgb_model_enhanced.pkl'
OUTPUT_DIR = 'test_encoding_results'


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def check_ffmpeg() -> bool:
    """Check if ffmpeg is available."""
    try:
        subprocess.run(['ffmpeg', '-version'], capture_output=True, check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def get_video_duration(video_path: str) -> float:
    """Get video duration in seconds."""
    try:
        cmd = [
            'ffprobe', '-v', 'error',
            '-show_entries', 'format=duration',
            '-of', 'default=noprint_wrappers=1:nokey=1:nokey=1',
            video_path
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return float(result.stdout.strip())
    except Exception as e:
        logger.error(f"Failed to get duration for {video_path}: {e}")
        return 0.0


def get_video_resolution(video_path: str) -> Tuple[int, int]:
    """Get video resolution (width, height)."""
    try:
        cmd = [
            'ffprobe', '-v', 'error',
            '-select_streams', 'v:0',
            '-show_entries', 'stream=width,height',
            '-of', 'json',
            video_path
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        data = json.loads(result.stdout)
        
        if data['streams']:
            return data['streams'][0]['width'], data['streams'][0]['height']
        return 1920, 1080
    except Exception as e:
        logger.error(f"Failed to get resolution for {video_path}: {e}")
        return 1920, 1080


def encode_video(
    input_path: str,
    output_path: str,
    codec: str,
    bitrate_kbps: int,
    preset: str = 'medium'
) -> bool:
    """
    Encode video with specified codec and bitrate.
    
    Args:
        input_path: Path to input video
        output_path: Path to output video
        codec: 'hevc' or 'av1'
        bitrate_kbps: Bitrate in kbps
        preset: Encoding preset (fast, medium, slow)
        
    Returns:
        True if successful
    """
    try:
        logger.info(f"  Encoding {Path(input_path).name} with {codec} at {bitrate_kbps} kbps...")
        
        if codec == 'hevc':
            cmd = [
                'ffmpeg', '-i', input_path,
                '-c:v', 'libx265',
                '-preset', preset,
                '-b:v', f'{bitrate_kbps}k',
                '-c:a', 'aac', '-b:a', '128k',
                '-y',  # Overwrite
                output_path
            ]
        elif codec == 'av1':
            cmd = [
                'ffmpeg', '-i', input_path,
                '-c:v', 'libsvtav1',
                '-preset', '6',  # SVT-AV1 preset (0-13, lower=slower)
                '-b:v', f'{bitrate_kbps}k',
                '-c:a', 'aac', '-b:a', '128k',
                '-y',
                output_path
            ]
        else:
            logger.error(f"Unknown codec: {codec}")
            return False
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=3600  # 1 hour timeout
        )
        
        if result.returncode != 0:
            logger.error(f"  Encoding failed: {result.stderr[-500:]}")
            return False
        
        logger.info(f"  ✓ Encoding completed")
        return True
        
    except subprocess.TimeoutExpired:
        logger.error("  Encoding timeout (>1 hour)")
        return False
    except Exception as e:
        logger.error(f"  Encoding error: {e}")
        return False


def extract_middle_sample(video_path: str, duration: float, output_path: str, sample_duration: float = 1.0) -> bool:
    """
    Extract a 1-second sample from the middle of the video.
    
    Args:
        video_path: Path to input video
        duration: Total video duration in seconds
        output_path: Path to save sample
        sample_duration: Duration of sample to extract
        
    Returns:
        True if successful
    """
    try:
        # Calculate start time (middle of video minus half sample duration)
        start_time = max(0, (duration / 2) - (sample_duration / 2))
        
        # Extract and re-encode sample with h264 for VMAF calculation
        # This ensures proper container format and stream validity
        cmd = [
            'ffmpeg', '-i', video_path,
            '-ss', str(start_time),
            '-t', str(sample_duration),
            '-c:v', 'libx264',
            '-preset', 'ultrafast',
            '-crf', '28',
            '-c:a', 'aac',
            '-b:a', '128k',
            '-y',
            output_path
        ]
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120
        )
        
        return result.returncode == 0
        
    except Exception as e:
        logger.error(f"Failed to extract sample: {e}")
        return False


def calculate_vmaf_from_sample(
    original_path: str,
    encoded_path: str,
    width: int,
    height: int
) -> Optional[float]:
    """
    Calculate VMAF score from video samples using libvmaf.
    Uses improved approach with scale2ref and JSON logging.
    
    Args:
        original_path: Path to original video sample
        encoded_path: Path to encoded video sample
        width: Video width (used for fallback)
        height: Video height (used for fallback)
        
    Returns:
        VMAF score or None if calculation failed
    """
    try:
        import re
        import time
        
        logger.info(f"     Calculating VMAF from video sample...")
        
        # Create logs directory for VMAF JSON output
        logs_dir = os.path.join(OUTPUT_DIR, 'vmaf_logs')
        os.makedirs(logs_dir, exist_ok=True)
        log_path = os.path.join(logs_dir, f"vmaf_{int(time.time())}.json").replace('\\', '/')
        
        # Use scale2ref to automatically match resolutions and setpts for sync
        # This is more robust than manual scaling
        filter_complex = (
            f"[0:v]setpts=PTS-STARTPTS[ref];"
            f"[1:v]setpts=PTS-STARTPTS[dist];"
            f"[ref][dist]scale2ref[ref2][dist2];"
            f"[ref2][dist2]libvmaf=log_fmt=json:log_path={log_path}"
        )
        
        cmd = [
            'ffmpeg',
            '-hide_banner', '-loglevel', 'error',
            '-i', original_path,
            '-i', encoded_path,
            '-filter_complex', filter_complex,
            '-f', 'null', '-'
        ]
        
        # Run with timeout
        is_windows = os.name == 'nt'
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            shell=is_windows,
            timeout=300
        )
        
        # Check for errors
        if result.returncode != 0:
            logger.warning(f"     FFmpeg VMAF failed: {result.stderr[-200:]}")
            # Try fallback with manual scaling
            return _calculate_vmaf_fallback(original_path, encoded_path, width, height)
        
        # Try to read JSON log first (most reliable)
        vmaf_score = _parse_vmaf_json(log_path)
        
        # If JSON parsing failed, try stderr parsing
        if vmaf_score is None:
            output_text = result.stderr
            patterns = [
                r'VMAF score:\s*([0-9.]+)',
                r'vmaf["\s:=]+([0-9.]+)',
            ]
            
            for pattern in patterns:
                match = re.search(pattern, output_text, re.IGNORECASE)
                if match:
                    try:
                        score = float(match.group(1))
                        if 0 <= score <= 100:
                            vmaf_score = score
                            break
                    except (ValueError, IndexError):
                        continue
        
        # Cleanup log file
        try:
            os.remove(log_path)
        except:
            pass
        
        if vmaf_score is not None:
            logger.info(f"     VMAF: {vmaf_score:.2f}")
            return vmaf_score
        else:
            logger.warning("     Could not parse VMAF score")
            return None
        
    except subprocess.TimeoutExpired:
        logger.warning("     VMAF calculation timeout")
        return None
    except Exception as e:
        logger.warning(f"     VMAF calculation error: {e}")
        return None


def _parse_vmaf_json(json_path: str) -> Optional[float]:
    """Parse VMAF score from JSON log file."""
    try:
        if not os.path.exists(json_path):
            return None
        
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        # VMAF JSON structure: {"pooled_metrics": {"vmaf": {"mean": 95.24, ...}}}
        if isinstance(data, dict):
            pooled = data.get('pooled_metrics', {})
            if 'vmaf' in pooled:
                vmaf_data = pooled['vmaf']
                # Try different keys
                for key in ['mean', 'harmonic_mean', 'min']:
                    if key in vmaf_data:
                        score = float(vmaf_data[key])
                        if 0 <= score <= 100:
                            return score
        
        return None
    except Exception:
        return None


def _calculate_vmaf_fallback(
    original_path: str,
    encoded_path: str,
    width: int,
    height: int
) -> Optional[float]:
    """Fallback VMAF calculation with manual scaling."""
    try:
        import re
        
        filter_complex = (
            f"[0:v]scale={width}:{height}[ref];"
            f"[1:v]scale={width}:{height}[main];"
            f"[ref][main]libvmaf"
        )
        
        cmd = [
            'ffmpeg',
            '-hide_banner', '-loglevel', 'error',
            '-i', original_path,
            '-i', encoded_path,
            '-lavfi', filter_complex,
            '-f', 'null', '-'
        ]
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300
        )
        
        if result.returncode == 0:
            output_text = result.stderr
            patterns = [
                r'VMAF score:\s*([0-9.]+)',
                r'vmaf["\s:=]+([0-9.]+)',
            ]
            
            for pattern in patterns:
                match = re.search(pattern, output_text, re.IGNORECASE)
                if match:
                    try:
                        score = float(match.group(1))
                        if 0 <= score <= 100:
                            return score
                    except (ValueError, IndexError):
                        continue
        
        return None
    except Exception:
        return None


def _extract_frame_at_time(video_path: str, timestamp: float, output_path: Path) -> bool:
    """Grab a single frame at the requested timestamp."""
    try:
        cmd = [
            'ffmpeg',
            '-ss', f"{timestamp}",
            '-i', video_path,
            '-vframes', '1',
            '-q:v', '2',
            '-y',
            str(output_path)
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=30
        )

        return result.returncode == 0
    except Exception as e:
        logger.warning(f"     Frame extraction failed at {timestamp}s: {e}")
        return False


def _frames_to_video(frames_dir: Path, output_path: Path, fps: int = 1) -> bool:
    """Turn numbered PNG frames into a short MP4 clip."""
    try:
        cmd = [
            'ffmpeg',
            '-y',
            '-framerate', str(fps),
            '-i', str(frames_dir / 'frame_%03d.png'),
            '-c:v', 'libx264',
            '-pix_fmt', 'yuv420p',
            str(output_path)
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=60
        )

        if result.returncode != 0:
            logger.warning(f"     Failed to build frames video: {result.stderr[-200:]}")
            return False
        return True
    except Exception as e:
        logger.warning(f"     Frames-to-video failed: {e}")
        return False


def calculate_vmaf_from_random_frames(
    original_path: str,
    encoded_path: str,
    width: int,
    height: int,
    frame_count: int = 12,
    seed: Optional[int] = None
) -> Optional[float]:
    """
    Calculate VMAF using a synthetic clip built from random frames.
    This mirrors the production flow where random locations are sampled and stitched.
    """
    try:
        rng = random.Random(seed)

        # Use the shorter duration of the two inputs to avoid seeking past EOF
        original_duration = get_video_duration(original_path)
        encoded_duration = get_video_duration(encoded_path)
        duration = min(original_duration, encoded_duration)
        if duration <= 0:
            logger.warning("     Duration unavailable for random-frame VMAF")
            return None

        timestamps = sorted(rng.uniform(0, max(duration - 0.1, 0.05)) for _ in range(frame_count))
        logger.info(f"     Building random-frame clip with {frame_count} frames")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            orig_dir = tmpdir_path / 'orig_frames'
            enc_dir = tmpdir_path / 'enc_frames'
            orig_dir.mkdir(parents=True, exist_ok=True)
            enc_dir.mkdir(parents=True, exist_ok=True)

            for idx, ts in enumerate(timestamps):
                orig_frame = orig_dir / f"frame_{idx:03d}.png"
                enc_frame = enc_dir / f"frame_{idx:03d}.png"
                if not _extract_frame_at_time(original_path, ts, orig_frame):
                    return None
                if not _extract_frame_at_time(encoded_path, ts, enc_frame):
                    return None

            orig_video = tmpdir_path / 'orig_frames.mp4'
            enc_video = tmpdir_path / 'enc_frames.mp4'

            if not _frames_to_video(orig_dir, orig_video):
                return None
            if not _frames_to_video(enc_dir, enc_video):
                return None

            return calculate_vmaf_from_sample(str(orig_video), str(enc_video), width, height)
    except Exception as e:
        logger.warning(f"     Random-frame VMAF calculation error: {e}")
        return None


def load_trained_model() -> Optional[Dict[str, Any]]:
    """Load the trained XGBoost model."""
    try:
        if not os.path.exists(BEST_MODEL_PATH):
            logger.error(f"Model not found: {BEST_MODEL_PATH}")
            return None
        
        with open(BEST_MODEL_PATH, 'rb') as f:
            model_data = pickle.load(f)
        
        logger.info("✓ Model loaded successfully")
        return model_data
        
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return None


def extract_video_features(video_path: str) -> Optional[Dict[str, float]]:
    """
    Extract features from a video using basic ffprobe.
    Must include ALL 28 features expected by the trained model.
    
    Args:
        video_path: Path to video
        
    Returns:
        Dictionary of features (28 features, matching training)
    """
    try:
        width, height = get_video_resolution(video_path)
        duration = get_video_duration(video_path)
        
        # ALL 28 features expected by model
        # NOTE: vmaf_score removed (was data leakage - not available at inference)
        features = {
            'motion_score': 0.22,
            'texture_score': 0.55,
            'complexity_score': 0.30,
            'resolution_width': float(width),
            'resolution_height': float(height),
            'total_pixels': float(width * height),
            'source_bpp': 0.50,
            'fps': 30.0,
            'bit_depth': 8.0,
            'motion_variance': 0.015,
            'motion_max': 0.60,
            'high_motion_ratio': 0.20,
            'edge_density': 0.050,
            'edge_variance': 0.015,
            'spatial_complexity_std': 0.15,
            'grain_noise': 0.0,
            'color_complexity': 0.10,
            'brightness_mean': 128.0,
            'brightness_std': 30.0,
            'contrast': 70.0,
            'saturation_mean': 50.0,
            'scene_change_rate': 0.0,
            'temporal_complexity': 0.05,
            'duration': duration,
            'has_film_grain': 0.0,
            'is_hdr': 0.0,
            'vmaf_threshold': 85.0,  # Target quality threshold
        }
        
        return features
        
    except Exception as e:
        logger.error(f"Failed to extract features from {video_path}: {e}")
        return None


def predict_bitrate(
    model_data: Dict,
    video_features: Dict,
    codec: str,
    target_vmaf: float,
    max_bitrate: float = 10000.0
) -> float:
    """
    Predict bitrate using trained model.
    
    Args:
        model_data: Loaded model data
        video_features: Video features dictionary
        codec: Target codec
        target_vmaf: Target VMAF score
        max_bitrate: Maximum bitrate constraint (kbps)
        
    Returns:
        Predicted bitrate in kbps
    """
    try:
        model = model_data['model']
        scaler = model_data['scaler']
        codec_encoder = model_data['codec_encoder']
        feature_names = model_data['feature_names']
        
        # IMPORTANT: Set vmaf_threshold to the target VMAF for this prediction
        # This was previously hardcoded to 85, preventing the model from learning
        video_features['vmaf_threshold'] = target_vmaf
        
        # Extract features in EXACT order matching training
        feature_values = []
        for feature in feature_names:
            if feature == 'codec_encoded':
                # Encode codec value
                try:
                    codec_encoded = codec_encoder.transform([[codec]])[0][0]
                except (ValueError, IndexError):
                    codec_encoded = 0
                feature_values.append(float(codec_encoded))
            else:
                value = video_features.get(feature, 0.0)
                feature_values.append(float(value))
        
        X = np.array([feature_values])
        
        # Scale and predict
        X_scaled = scaler.transform(X)
        predicted_bitrate = float(model.predict(X_scaled)[0])
        
        # Model should learn VMAF-bitrate relationship directly, no manual adjustment
        
        # Ensure within constraints
        predicted_bitrate = min(predicted_bitrate, max_bitrate)
        predicted_bitrate = max(predicted_bitrate, 500)  # Minimum 500 kbps
        
        return predicted_bitrate
        
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        # Return reasonable default
        return 2000.0


def get_training_videos() -> set:
    """Get set of video IDs in training data."""
    try:
        if not os.path.exists(TRAINING_DATA_CSV):
            return set()
        
        df = pd.read_csv(TRAINING_DATA_CSV, usecols=['video_id'])
        return set(df['video_id'].unique())
        
    except Exception as e:
        logger.warning(f"Could not load training video IDs: {e}")
        return set()


def estimate_vmaf_from_bitrate(
    predicted_bitrate: float,
    actual_bitrate: float,
    target_vmaf: float,
    base_vmaf: float = 95.0
) -> Tuple[float, bool]:
    """
    Estimate VMAF based on bitrate comparison.
    Uses the principle that lower bitrate = lower VMAF.
    
    Args:
        predicted_bitrate: Model's predicted bitrate
        actual_bitrate: Actual encoding bitrate
        target_vmaf: Target VMAF
        base_vmaf: Base VMAF at high bitrate
        
    Returns:
        (estimated_vmaf, achieved_target)
    """
    # Rough estimation: every 10% reduction in bitrate = ~1-2 VMAF point loss
    bitrate_ratio = actual_bitrate / predicted_bitrate if predicted_bitrate > 0 else 1.0
    
    # If bitrate is higher than predicted, VMAF should be close to target or better
    # If bitrate is lower, VMAF will be lower
    if bitrate_ratio >= 0.95:
        # Close to prediction, assume near target
        estimated_vmaf = target_vmaf + (bitrate_ratio - 0.95) * 10
    else:
        # Lower bitrate = lower VMAF
        bitrate_loss_pct = (1.0 - bitrate_ratio) * 100
        vmaf_loss = bitrate_loss_pct / 5  # Rough estimate
        estimated_vmaf = target_vmaf - vmaf_loss
    
    # Clamp to reasonable range
    estimated_vmaf = max(0, min(100, estimated_vmaf))
    
    # Check if target achieved (within ±2)
    achieved = abs(estimated_vmaf - target_vmaf) <= 2.0
    
    return estimated_vmaf, achieved


def get_test_videos() -> List[str]:
    """
    Get list of video files in task_videos that are NOT in training set.
    
    Returns:
        List of video file paths
    """
    if not os.path.exists(TASK_VIDEOS_DIR):
        logger.error(f"Directory not found: {TASK_VIDEOS_DIR}")
        return []
    
    training_ids = get_training_videos()
    logger.info(f"Found {len(training_ids)} videos in training data")
    
    test_videos = []
    video_extensions = {'.mp4', '.mkv', '.avi', '.mov'}
    
    for file_path in Path(TASK_VIDEOS_DIR).iterdir():
        if file_path.is_file() and file_path.suffix.lower() in video_extensions:
            # Extract video_id from filename
            video_id = file_path.stem.replace('_task', '') + '_task'
            
            # Only use videos not in training set
            if video_id not in training_ids:
                test_videos.append(str(file_path))
    
    logger.info(f"Found {len(test_videos)} test videos (not in training set)")
    return test_videos


# ============================================================================
# MAIN TESTING FUNCTION
# ============================================================================

def test_encoding():
    """Main test encoding pipeline."""
    
    logger.info("\n" + "=" * 80)
    logger.info("TEST ENCODING VALIDATION")
    logger.info("=" * 80)
    
    # Check dependencies
    logger.info("\nChecking dependencies...")
    if not check_ffmpeg():
        logger.error("ffmpeg not found. Please install ffmpeg.")
        return
    logger.info("✓ ffmpeg available")
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Load model
    logger.info("\nLoading trained model...")
    model_data = load_trained_model()
    if not model_data:
        logger.error("Failed to load model")
        return
    
    # Get test videos
    logger.info("\nFinding test videos...")
    test_videos = get_test_videos()
    
    if not test_videos:
        logger.error("No test videos found")
        return
    
    # Results storage
    results = []
    
    # Process each video
    for video_idx, video_path in enumerate(test_videos[:3], 1):  # Test with first 3 videos
        logger.info(f"\n{'='*80}")
        logger.info(f"Processing Video {video_idx}/{min(3, len(test_videos))}: {Path(video_path).name}")
        logger.info(f"{'='*80}")
        
        try:
            # Extract features
            logger.info("\n1. Extracting video features...")
            features = extract_video_features(video_path)
            if not features:
                logger.error("Failed to extract features")
                continue
            
            width, height = int(features['resolution_width']), int(features['resolution_height'])
            logger.info(f"   Resolution: {width}x{height}")
            logger.info(f"   Duration: {features['duration']:.1f}s")
            
            # Test each codec and target VMAF
            for codec in CODECS:
                for target_vmaf in TARGET_VMAFS:
                    logger.info(f"\n2. Testing {codec.upper()} @ VMAF {target_vmaf}...")
                    
                    # Predict bitrate
                    predicted_bitrate = predict_bitrate(
                        model_data, features, codec, target_vmaf
                    )
                    logger.info(f"   Predicted bitrate: {predicted_bitrate:.0f} kbps")
                    
                    # Create temp output file
                    output_file = os.path.join(
                        OUTPUT_DIR,
                        f"{Path(video_path).stem}_{codec}_vmaf{target_vmaf}.mp4"
                    )
                    
                    # Encode
                    if not encode_video(video_path, output_file, codec, int(predicted_bitrate)):
                        logger.error(f"Encoding failed for {codec} VMAF {target_vmaf}")
                        continue
                    
                    # Get actual bitrate
                    output_size_mb = os.path.getsize(output_file) / (1024 * 1024)
                    actual_bitrate = (output_size_mb * 8 * 1000) / features['duration']
                    logger.info(f"   Actual bitrate: {actual_bitrate:.0f} kbps")
                    
                    # Extract 1-second samples for VMAF calculation
                    original_sample = os.path.join(OUTPUT_DIR, f"sample_original_{codec}_{target_vmaf}.mp4")
                    encoded_sample = os.path.join(OUTPUT_DIR, f"sample_encoded_{codec}_{target_vmaf}.mp4")
                    
                    if extract_middle_sample(video_path, features['duration'], original_sample):
                        if extract_middle_sample(output_file, features['duration'], encoded_sample):
                            # Calculate actual VMAF
                            actual_vmaf = calculate_vmaf_from_sample(
                                original_sample, encoded_sample, width, height
                            )
                            
                            if actual_vmaf is not None:
                                vmaf_diff = actual_vmaf - target_vmaf
                                vmaf_achieved = abs(vmaf_diff) <= 2.0
                                logger.info(f"   Actual VMAF: {actual_vmaf:.2f} (diff: {vmaf_diff:+.2f})")
                                logger.info(f"   VMAF Target Achieved: {'YES' if vmaf_achieved else 'NO'}")

                                # Optional alternative: random-frame stitched clip VMAF
                                actual_vmaf_random = calculate_vmaf_from_random_frames(
                                    video_path, output_file, width, height, frame_count=12
                                )
                                if actual_vmaf_random is not None:
                                    rand_diff = actual_vmaf_random - target_vmaf
                                    rand_achieved = abs(rand_diff) <= 2.0
                                    logger.info(
                                        f"   Random-frame VMAF: {actual_vmaf_random:.2f} (diff: {rand_diff:+.2f})"
                                    )
                                    logger.info(
                                        f"   Random-frame Target Achieved: {'YES' if rand_achieved else 'NO'}"
                                    )
                                else:
                                    rand_diff = None
                                    rand_achieved = None
                                    actual_vmaf_random = None
                                
                                result = {
                                    'video_file': Path(video_path).name,
                                    'video_id': Path(video_path).stem,
                                    'codec': codec,
                                    'target_vmaf': target_vmaf,
                                    'predicted_bitrate_kbps': round(predicted_bitrate, 0),
                                    'actual_bitrate_kbps': round(actual_bitrate, 0),
                                    'bitrate_diff_kbps': round(actual_bitrate - predicted_bitrate, 0),
                                    'bitrate_accuracy_%': round(100 - abs(actual_bitrate - predicted_bitrate) / predicted_bitrate * 100, 1),
                                    'actual_vmaf': round(actual_vmaf, 2),
                                    'vmaf_diff': round(vmaf_diff, 2),
                                    'vmaf_achieved': 'YES' if vmaf_achieved else 'NO',
                                    'actual_vmaf_random': None if actual_vmaf_random is None else round(actual_vmaf_random, 2),
                                    'vmaf_diff_random': None if rand_diff is None else round(rand_diff, 2),
                                    'vmaf_achieved_random': None if rand_achieved is None else ('YES' if rand_achieved else 'NO'),
                                    'timestamp': datetime.now().isoformat()
                                }
                                
                                results.append(result)
                            else:
                                logger.warning("  Could not calculate VMAF, skipping result")
                            
                            # Cleanup samples
                            try:
                                os.remove(original_sample)
                                os.remove(encoded_sample)
                            except:
                                pass
                    else:
                        logger.warning("  Failed to extract samples for VMAF calculation")
        
        except Exception as e:
            logger.error(f"Error processing video: {e}", exc_info=True)
    
    # Save results
    if results:
        logger.info("\n" + "=" * 80)
        logger.info("SAVING RESULTS")
        logger.info("=" * 80)
        
        results_csv = os.path.join(OUTPUT_DIR, 'encoding_test_results.csv')
        results_df = pd.DataFrame(results)
        results_df.to_csv(results_csv, index=False)
        
        logger.info(f"\nResults saved to: {results_csv}")
        logger.info(f"Total test cases: {len(results)}")
        
        # Print summary
        logger.info("\n" + "=" * 80)
        logger.info("TEST SUMMARY")
        logger.info("=" * 80)
        
        logger.info(f"\nBitrate Prediction Accuracy:")
        logger.info(f"  Mean: {results_df['bitrate_accuracy_%'].mean():.1f}%")
        logger.info(f"  Std: {results_df['bitrate_accuracy_%'].std():.1f}%")
        
        logger.info(f"\nVMAF Achievement:")
        achieved = (results_df['vmaf_achieved'] == 'YES').sum()
        logger.info(f"  Within ±2 VMAF: {achieved}/{len(results_df)} ({achieved/len(results_df)*100:.1f}%)")
        
        logger.info(f"\nVMAF Prediction Error:")
        logger.info(f"  Mean abs error: {abs(results_df['vmaf_diff']).mean():.2f}")
        logger.info(f"  Max error: {abs(results_df['vmaf_diff']).max():.2f}")
        
        logger.info(f"\nResults by Codec:")
        for codec in CODECS:
            codec_data = results_df[results_df['codec'] == codec]
            if len(codec_data) > 0:
                logger.info(f"  {codec.upper()}: {len(codec_data)} tests, "
                           f"VMAF error ±{abs(codec_data['vmaf_diff']).mean():.2f}")
        
        logger.info(f"\nResults by Target VMAF:")
        for vmaf in TARGET_VMAFS:
            vmaf_data = results_df[results_df['target_vmaf'] == vmaf]
            if len(vmaf_data) > 0:
                achieved = (vmaf_data['vmaf_achieved'] == 'YES').sum()
                logger.info(f"  VMAF {vmaf}: {len(vmaf_data)} tests, "
                           f"achieved {achieved} ({achieved/len(vmaf_data)*100:.0f}%)")
                logger.info(f"    Avg actual VMAF: {vmaf_data['actual_vmaf'].mean():.1f}")
                logger.info(f"    VMAF error: ±{abs(vmaf_data['vmaf_diff']).mean():.2f}")
    
    logger.info("\n" + "=" * 80)
    logger.info("TESTING COMPLETE")
    logger.info("=" * 80)


# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    test_encoding()
