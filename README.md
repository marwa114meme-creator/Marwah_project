# Cloud AI Deepfake Detection

## COS7054 – Coursework 2

### Project Overview
 
Individual coursework for COS7054 Cloud AI (University of Bradford). 
Detection of manipulated faces in images and videos with a baseline CNN and a fine-tuned EfficientNet-B0, 
evaluated on Celeb-DF v2 and, without retraining, on the 140k Real and Fake Faces dataset.

## Data 
- **Celeb-DF v2** (590 real and 5,639 fake videos): access by request form (see https://github.com/yuezunli/celeb-deepfakeforensics). 
Used for training, validation and in-dataset testing. The split is by video: the official test list (518 videos: 178 real, 340 fake), 
with 15% of the training videos held out for validation. 
- Faces were cropped with MTCNN (224 x 224, 20 px margin): 20 frames per real video and 3 per fake video in training, 
20 per real and 10 per fake video in testing; 37,067 crops in total. 
- **140k Real and Fake Faces** (Kaggle: xhlulu/140k-real-and-fake-faces; Flickr-Faces-HQ real photos and StyleGAN fakes, 256 x 256): 
used only for cross-dataset evaluation, 5,000 test images (2,500 per class).

### Models
Two deep learning models were implemented and evaluated:
- **Baseline CNN:** four convolutional blocks trained from scratch (389,633 parameters); 6 epochs, AdamW, learning rate 1e-3, batch size 64. 
- **EfficientNet-B0:** ImageNet-pretrained and fine-tuned (4,008,829 parameters); 4 epochs, AdamW, learning rate 1e-4, batch size 64. 
- The checkpoint with the best validation AUC was kept. Both models were trained in an earlier Colab session on a T4 GPU; 
the notebook reloads the saved weights (`RUN_TRAINING = False`). 


### Evaluation
The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

Additional experiments include:

- Video-level prediction and frame aggregation.
- Cross-dataset generalisation.
- Image degradation and sharpness analysis.
- Error analysis and prediction visualisation.
- A production-style inference module.

### Key Results

| Model | Evaluation | Accuracy | ROC-AUC |
|---|---|---:|---:|
| Baseline CNN | Celeb-DF Frame | 80.34% | 88.25% |
| EfficientNet-B0 | Celeb-DF Frame | 95.76% | 99.31% |
| Baseline CNN | Celeb-DF Video | 83.59% | 91.18% |
| EfficientNet-B0 | Celeb-DF Video | 98.84% | 99.97% |
| Baseline CNN | 140k Cross-Dataset | 47.18% | 46.42% |
| EfficientNet-B0 | 140k Cross-Dataset | 49.56% | 47.72% |

Video level means the mean of the frame scores of a video. At video level EfficientNet-B0 makes 6 errors in 518 videos 
(4 missed fakes and 2 false alarms); the baseline makes 85. Cross-dataset performance is at chance level.

Other analyses in the notebook: image statistics and sharpness comparison between the two datasets, frame-aggregation methods, 
error analysis, and a production-style inference module.


## Limitations 
- The Celeb-DF split is by video, not by person: every identity in the test set also appears in the training set (inferred from file names). 
- Small test set (518 videos). The cross-dataset test is in one direction only (Celeb-DF to 140k) and uses 5,000 images. 
- EfficientNet-B0 labels almost all 140k images as real, with high confidence. 
- Face-crop extraction (MTCNN) was run in an earlier session; this notebook restores the saved crops from Google Drive and does not contain the extraction code. 
- The AWS cloud architecture is a design proposed in the report; it was not deployed. 
- The inference module was tested on a handful of images and two videos only. 
 
## How to run 
1. Open the notebook in Google Colab. A CPU runtime is enough for evaluation; a GPU is needed only to retrain. 
2. Request Celeb-DF v2 (form linked above). The notebook expects on Google Drive: `faces.zip` or a `faces/` folder with the face crops, 
the trained weights in `models/`, and (for the video demo) `Celeb-DF-v2.zip`. Edit the paths in the first cell to match your Drive. 
3. Create a Kaggle API token and save `kaggle.json` in the root of your Drive (used to download the 140k test images). 
4. Run the cells in order. The first run computes and caches predictions on Drive 
(roughly 20 minutes for the Celeb-DF test split and 17 for the 140k images on CPU). 
 
## Environment 
Python 3.13.18, PyTorch 2.14.1, torchvision 0.29.1, scikit-learn 1.6.1, NumPy 2.4.6, pandas 2.2.3, 
plus OpenCV, SciPy, Matplotlib and facenet-pytorch (MTCNN).

=====================================================

## AWS-Based MLOps Workflow

As part of this project, a basic cloud-based MLOps workflow was implemented using Amazon Web Services (AWS), focusing on model artifact storage, environment preparation, and inference testing.

### AWS Services Used

- **Amazon S3:** Used to store the trained EfficientNet-B0 model, inference script, model metadata, prediction files, and experiment results.
- **Amazon SageMaker Notebook Instance:** Used as a cloud-based environment to load the trained model and perform inference testing.
- **PyTorch:** Used to load and execute the trained deep learning model.

### Model Storage and Organisation

The project artifacts were organised in Amazon S3 under the following structure:

```text
deepfake-detection-cw2/
│
├── README.txt
├── deepfake_detector_effnet_b0.pt
├── deepfake_inference.py
├── model_metadata.json
│
└── results/
    ├── test_predictions.csv
    ├── crossdataset_predictions.csv
    ├── inference_test_result.json
    └── sagemaker_inference_test.json
```

### SageMaker Inference Workflow

The following steps were successfully completed:

1. Prepared an Amazon SageMaker Notebook Instance.
2. Configured the Python environment with CPU-based PyTorch and Torchvision.
3. Connected to Amazon S3 and retrieved the project artifacts.
4. Downloaded the trained EfficientNet-B0 model and inference script.
5. Loaded the trained model using the custom `DeepfakeDetector` class.
6. Executed image-level inference within SageMaker.
7. Saved the inference output as a JSON file and uploaded it to Amazon S3.

### Inference Test Result

A technical inference test was successfully performed using a test face image.

| Metric | Result |
|---|---|
| Model | EfficientNet-B0 |
| Model Version | 1.0.0 |
| Predicted Label | Real |
| Fake Probability | 0.2306 |
| Confidence | 0.7694 |
| Execution Status | Success |

The test confirmed that the trained model could be loaded and executed successfully in the SageMaker environment.

This single-image test demonstrates successful inference execution and should not be interpreted as a measure of model accuracy or generalisation performance.

### MLOps Scope and Limitations

This implementation demonstrates a basic MLOps workflow through cloud-based model storage, artifact organisation, environment preparation, and inference execution.

Advanced MLOps capabilities such as automated pipelines, continuous deployment, model monitoring, and SageMaker Model Registry were not implemented in this project.

### Author

Marwah Zoubayk

COS7054 – Coursework 2
