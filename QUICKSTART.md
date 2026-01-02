# Quick Start Guide

## Project Organization
✅ All files are now organized into three main folders:
- **models/** - ML training and model files (5 files)
- **utilities/** - Helper functions (5 files)  
- **test/** - Test and debug scripts (13 files)

## Run the Training
```bash
cd models
python train_enhanced_models.py
```
This trains:
- Random Forest
- XGBoost (best model)
- 3 Neural Network architectures

## Test on Unseen Videos
```bash
cd test
python test_encoding_validation.py
```
This:
1. Loads the best trained model (XGBoost)
2. Encodes 5 test videos from task_videos/
3. Predicts bitrates using the model
4. Calculates actual VMAF scores
5. Saves results to test_encoding_results/encoding_test_results.csv

## Key Files

### Model Training
- `models/train_enhanced_models.py` - Main training script
- `models/ml_model_classical.py` - ML models implementation
- `models/ml_model_neural_network.py` - Neural network models
- `models/merge_training_data.py` - Data merging (7,352 videos)

### Testing
- `test/test_encoding_validation.py` - Main test script
- `test/test_vmaf_reencode.py` - VMAF calculation test
- `test/fix_model.py` - Model feature dimension fix

### Utilities
- `utilities/extract_video_features.py` - Feature extraction
- `utilities/fetch_and_download.py` - Download utilities

## Model Performance
**Best Model: XGBoost**
- RMSE: 2,211 kbps
- MAE: 985 kbps
- R²: 0.8048
- Training videos: 7,352
- Test videos: 3,865 (unseen)

## Codecs Supported
- **HEVC**: libx265, preset 6
- **AV1**: libsvtav1, preset 6

## Target Quality (VMAF)
- 93 (highest quality)
- 89 (medium quality)
- 85 (baseline quality)

## Results
View results after testing:
```bash
cat test_encoding_results/encoding_test_results.csv
```

## Documentation
- `PROJECT_STRUCTURE.md` - Detailed structure documentation
- `PROJECT_TREE.txt` - Visual project tree
- `models/TRAINING_RESULTS_SUMMARY.md` - Training metrics

---
Last organized: December 31, 2025
