# Cloud AI Deepfake Detection

## COS7054 – Coursework 2

### Project Overview
 
Individual coursework for COS7054 Cloud AI (University of Bradford). 
Detection of manipulated faces in images and videos with a baseline CNN and a fine-tuned EfficientNet-B0, 
evaluated on Celeb-DF v2 and, without retraining, on the 140k Real and Fake Faces dataset.

### Models
Two deep learning models were implemented and evaluated:

- **Baseline CNN:** A convolutional neural network used as a baseline model.
- **EfficientNet-B0:** A pretrained EfficientNet model fine-tuned for deepfake detection.

### Datasets
The project uses:

- **Celeb-DF:** For model training, validation and in-dataset testing.
- **140k Real and Fake Faces:** For cross-dataset evaluation.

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

The results demonstrate strong performance on Celeb-DF, while cross-dataset evaluation reveals significant generalisation challenges.

### Project Structure

```text
Marwah_project/
│
├── CW2_Deepfake_detection_MarwahZoubayk.ipynb
├── README.md
└── deepfake_inference.py
```

Additional results and visualisations are generated during notebook execution.

### Technologies Used

- Python
- PyTorch
- Torchvision
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Google Colab

### How to Run

1. Open the Jupyter Notebook using Google Colab.
2. Connect Google Drive.
3. Prepare the required datasets.
4. Install the required Python libraries.
5. Run the notebook cells in order.

### Limitations

Although EfficientNet-B0 achieved strong results on Celeb-DF, its performance dropped significantly on the 140k dataset. This highlights the challenge of cross-dataset generalisation in deepfake detection.

### Author

Marwah Zoubayk

COS7054 – Coursework 2
