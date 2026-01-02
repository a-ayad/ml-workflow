# Project Structure

This project is organized into functional folders for better maintainability.

## Folder Organization

### `/models/` - Machine Learning & Training
Training scripts and model implementations for bitrate prediction.

**Files:**
- `ml_model_classical.py` - Classical ML models (Random Forest, XGBoost)
- `ml_model_neural_network.py` - Neural network models (TensorFlow/Keras)
- `train_enhanced_models.py` - Main training script using enriched data
- `merge_training_data.py` - Merges video_features.csv with new_rows.csv
- `compare_models.py` - Model comparison and evaluation
- `TRAINING_RESULTS_SUMMARY.md` - Training results and metrics

**Key Models:**
- **XGBoost (Best):** RMSE 2,211 kbps, MAE 985 kbps, R² 0.8048
- **Random Forest:** RMSE 2,217 kbps, MAE 1,008 kbps, R² 0.8037
- **Neural Networks:** 3 architectures (small, medium, large)

### `/utilities/` - Helper Functions & Utilities
General purpose utility scripts and helper functions.

**Files:**
- `extract_video_features.py` - Extracts features from video files
- `connect_postgres.py` - PostgreSQL connection utilities
- `connect_and_display.py` - Data display utilities
- `convert_csv.py` - CSV conversion utilities
- `fetch_and_download.py` - Download and fetch utilities

### `/test/` - Testing & Debugging
Test scripts, debug tools, and validation scripts.

**Files:**
- `test_encoding_validation.py` - Main test encoding validation script
- `test_features_quick.py` - Quick feature extraction validation
- `test_features_quick_v2.py` - Improved feature validation
- `test_vmaf_*.py` - VMAF calculation tests
- `test_encode_vmaf.py` - Encoding + VMAF test
- `debug_vmaf*.py` - VMAF debugging scripts
- `check_libvmaf.py` - FFmpeg libvmaf configuration check
- `check_model_features.py` - Model feature diagnostic tool
- `fix_model.py` - Model repair/fixing utility

### `/data/` - Training & Test Data
- `enriched_training_data.csv` - Merged training data (7,352 videos with VMAF)
- `new_rows.csv` - VMAF and encoding results
- `new_rows_converted.csv` - Converted VMAF data
- `video_features.csv` - Original 9,020 video features

### `/models/` - Saved Model Artifacts
(Also contains trained model pickle files)
- `classical_rf_model_enhanced.pkl` - Random Forest model
- `classical_xgb_model_enhanced.pkl` - XGBoost model (best)
- `neural_network_*_enhanced*.pkl` - Neural network models

### `/task_videos/` - Test Videos
3,865 unseen test videos for validation (not in training set)

### `/test_encoding_results/` - Test Output
Results from test encoding validation:
- `encoding_test_results.csv` - Test results with VMAF scores

## Running the Project

### 1. Train Models
```bash
cd models
python train_enhanced_models.py
```

### 2. Test on Unseen Videos
```bash
cd test
python test_encoding_validation.py
```

### 3. Debug/Check
```bash
cd test
python check_model_features.py          # Check model features
python test_vmaf_reencode.py            # Test VMAF calculation
```

## Dependencies

Required packages:
- pandas, numpy
- scikit-learn (RandomForest, StandardScaler, LabelEncoder)
- xgboost
- tensorflow/keras
- ffmpeg, ffprobe
- matplotlib

Install with:
```bash
pip install -r requirements.txt
```

## Model Details

**Training Data:** 7,352 videos with:
- 26 video features (motion, texture, resolution, etc.)
- Ground truth VMAF scores (85-100)
- Actual bitrates used (30-105,080 kbps)

**Inference Features:** 28 features
- 26 video features + vmaf_score + vmaf_threshold + codec_encoded

**Best Model:** XGBoost
- Predicts optimal bitrate for target VMAF
- Supports HEVC (libx265) and AV1 (libsvtav1) codecs
- Target VMAFs: 85, 89, 93

## Encoding & VMAF

**Codecs:**
- HEVC: libx265, preset 6
- AV1: libsvtav1, preset 6

**VMAF Calculation:**
- Uses FFmpeg libvmaf filter
- Calculates on 1-second samples from middle of video
- Scores range 0-100 (higher is better)

## File Relationships

```
models/
  ├─ ml_model_classical.py
  ├─ ml_model_neural_network.py
  ├─ train_enhanced_models.py (imports the above)
  └─ merge_training_data.py

test/
  └─ test_encoding_validation.py (uses models/classical_xgb_model_enhanced.pkl)

utilities/
  └─ Helper functions for other scripts
```
