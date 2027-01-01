# Cloud AI Deepfake Detection

## COS7054 – Coursework 2

### Project Overview
Individual coursework for COS7054 Cloud AI (University of Bradford).
Detection of manipulated faces in images and videos with a baseline CNN and a fine-tuned EfficientNet-B0,
evaluated on Celeb-DF v2 and, without retraining, on the 140k Real and Fake Faces dataset.

## Data
- **Celeb-DF v2** (590 real and 5,639 fake videos): access by request form (see https://github.com/yuezunli/celeb-deepfakeforensics).
  Used for training, validation and in-dataset testing. The split is by video: the official test list
  (518 videos: 178 real, 340 fake), with 15% of the training videos held out for validation.
- Faces were cropped with MTCNN (224 x 224, 20 px margin): 20 frames per real video and 3 per fake video in
  training, 20 per real and 10 per fake video in testing (37,067 crops).
- **Data cleaning:** exact duplicates (125) and crops without a clearly detected face (215, MTCNN confidence
  below 0.95) were removed from the training and test data, leaving 36,727 crops
  (25,135 training, 4,691 validation, 6,901 test).
- **140k Real and Fake Faces** (Kaggle: xhlulu/140k-real-and-fake-faces; Flickr-Faces-HQ real photos and
  StyleGAN fakes, 256 x 256): used only for cross-dataset evaluation, 5,000 test images (2,500 per class).

## Models
- **Baseline CNN:** four convolutional blocks trained from scratch (389,633 parameters); 6 epochs, AdamW,
  learning rate 1e-3, batch size 64.
- **EfficientNet-B0:** ImageNet-pretrained and fine-tuned (4,008,829 parameters); 4 epochs, AdamW,
  learning rate 1e-4, batch size 64.

Both models were trained on the cleaned data on a Colab T4 GPU. The checkpoint with the best validation AUC was kept.

## Evaluation
Accuracy, precision, recall, F1-score and ROC-AUC, plus frame aggregation, cross-dataset testing,
sharpness analysis, error analysis and a reusable inference module.

## Key Results

| Model | Evaluation | Accuracy | ROC-AUC |
|---|---|---:|---:|
| Baseline CNN | Celeb-DF Frame | 78.15% | 87.14% |
| EfficientNet-B0 | Celeb-DF Frame | 96.10% | 99.41% |
| Baseline CNN | Celeb-DF Video | 79.34% | 90.55% |
| EfficientNet-B0 | Celeb-DF Video | 99.42% | 99.98% |
| Baseline CNN | 140k Cross-Dataset | 47.48% | 46.81% |
| EfficientNet-B0 | 140k Cross-Dataset | 51.06% | 55.29% |

Video level is the mean of a video's frame scores. EfficientNet-B0 makes 3 errors in 518 videos
(1 missed fake and 2 false alarms); the baseline makes 107. Cross-dataset performance is close to chance.

## Limitations
- The split is by video, not by person: every test identity also appears in the training set.
- Small test set (518 videos). The cross-dataset test is in one direction only and uses 5,000 images.
- EfficientNet-B0 labels most 140k images as real.
- Face-crop extraction is in a separate notebook (01_Face_Extraction.ipynb), which is run first.- The inference module was tested on a few images and two videos only.

## How to Run
Run `01_Face_Extraction.ipynb` first to create the face crops, then run the detection notebook:

1. Open the detection notebook in Google Colab with a GPU runtime.
2. Request Celeb-DF v2. The notebooks expect `Celeb-DF-v2.zip` on Google Drive. The detection notebook
   also expects `faces.zip` or a `faces/` folder. Edit the paths in the first cells.
3. Save your own `kaggle.json` in the root of your Drive.
4. Run the cells in order. Set `RUN_TRAINING = True` to train, or `False` to reload weights from `models_clean/`.

### Environment & Saved Artifacts 

* **Software Environment:**
* Python: `3.13.18`
* PyTorch: `2.14.1+cu130`
* Torchvision: `0.29.1+cu130`
* Scikit-learn: `1.6.1`
* NumPy: `2.4.6`
* Pandas: `2.2.3`

* **Saved Model & Result Files (`models_clean/`):**
* `baseline_cnn.pt` & `effnet_b0.pt` (Trained model weights)
* `deepfake_detector_effnet_b0.pt` & `deepfake_inference.py` (Deployment model & inference script)
* `test_predictions.csv` & `crossdataset_predictions.csv` (Evaluation predictions)
* `results.json` (Performance metrics)

## AWS-Based MLOps Workflow

A basic cloud workflow was implemented on AWS for model artifact storage and inference testing.

- **Amazon S3:** stores the EfficientNet-B0 model, inference script, metadata and results.
- **Amazon SageMaker Notebook Instance:** loads the model and runs inference (CPU-based PyTorch).

```text
deepfake-detection-cw2/
├── README.txt
├── deepfake_detector_effnet_b0.pt
├── deepfake_inference.py
├── model_metadata.json
└── results/
    ├── test_predictions.csv
    ├── crossdataset_predictions.csv
    ├── inference_test_result.json
    └── sagemaker_inference_test.json
```

Steps: prepare the notebook instance, install PyTorch and Torchvision, retrieve the artifacts from S3,
load the model with the `DeepfakeDetector` class, run image-level inference, and upload the JSON result to S3.

| Inference test | Result |
|---|---|
| Model | EfficientNet-B0 |
| Predicted label | Real|
| Fake probability | 0.1033 |
| Confidence | 0.8967 |

This single-image test shows that inference runs; it does not measure accuracy.

**Scope:** automated pipelines, continuous deployment, model monitoring, SageMaker Model Registry and a
live endpoint were not implemented.

## Author
Marwah Zoubayk 

## UB Number
25023418
