# 🐱🐶 Cats vs Dogs Classifier

A deep learning image classifier that tells cats from dogs, built with **TensorFlow / Keras** in a Jupyter Notebook. The project compares a **CNN trained from scratch** against a **transfer learning** model (MobileNetV2 pre-trained on ImageNet) and evaluates both with accuracy, precision, recall and F1.

## Tech Stack

| Component        | Technology                                        |
|------------------|---------------------------------------------------|
| Programming      | Python 3.9+                                       |
| Environment      | Jupyter Notebook                                  |
| Deep Learning    | TensorFlow / Keras                                |
| Models           | Baseline CNN, MobileNetV2 (transfer learning)     |
| Image Processing | OpenCV, PIL (Pillow)                              |
| Dataset          | [Kaggle Dogs vs. Cats](https://www.kaggle.com/c/dogs-vs-cats/data) |
| Evaluation       | Accuracy, Precision, Recall, F1, ROC-AUC          |

## Project Structure

```
.
├── cats_vs_dogs_classifier.ipynb   # main notebook (end-to-end pipeline)
├── README.md
├── data/                           # raw Kaggle download (created by notebook)
├── dataset/                        # cleaned train/val/test split (created by notebook)
│   ├── train/{cats,dogs}/
│   ├── val/{cats,dogs}/
│   └── test/{cats,dogs}/
├── baseline_cnn.keras              # saved baseline model (after training)
└── cats_vs_dogs_mobilenetv2.keras  # saved final model (after training)
```

## Dataset

- **Source:** Kaggle *Dogs vs. Cats* competition: 25,000 labeled training images (12,500 cats, 12,500 dogs), named `cat.N.jpg` / `dog.N.jpg`.
- **Split used here:** 80% train / 10% validation / 10% test, stratified per class (seed = 42).
- The Kaggle `test1.zip` is unlabeled, so the test set is carved out of the labeled training images.
- A few files in the dataset are corrupt; the notebook verifies every image with PIL and OpenCV and skips unreadable ones.
- **Class encoding:** `cats = 0`, `dogs = 1` (Keras sorts folders alphabetically). Dog is the positive class for precision / recall / F1.

## Setup

### 1. Install dependencies

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install tensorflow opencv-python pillow scikit-learn matplotlib seaborn pandas jupyter kaggle
```

A GPU is strongly recommended (a free Google Colab GPU works well). On CPU, reduce `IMG_SIZE` or the number of epochs.

### 2. Get the dataset

**Option A: Kaggle API (automatic, done inside the notebook)**

1. On Kaggle go to *Settings → Create New Token* to download `kaggle.json`.
2. Place it at `~/.kaggle/kaggle.json` (Windows: `C:\Users\<you>\.kaggle\kaggle.json`).
3. **Accept the competition rules** on the [dataset page](https://www.kaggle.com/c/dogs-vs-cats/data). Without this the download fails with a 403 error.

**Option B: Manual download**

Download `train.zip` from the dataset page and put it in a `data/` folder next to the notebook. The notebook extracts it for you.

### 3. Run the notebook

```bash
jupyter notebook cats_vs_dogs_classifier.ipynb
```

Run the cells top to bottom.

## Methodology

1. **Data cleaning:** verify and filter corrupt images (PIL + OpenCV).
2. **Splitting:** train / val / test folder structure.
3. **Input pipeline:** `image_dataset_from_directory` at 160×160, batch size 32, `prefetch` for speed.
4. **Augmentation:** random horizontal flip, rotation, zoom and contrast (active only during training).
5. **Model A, baseline CNN:** 4 conv blocks (32→64→128→256 filters) with BatchNorm and MaxPooling, followed by GlobalAveragePooling, Dropout(0.5) and a sigmoid output.
6. **Model B, MobileNetV2 transfer learning:**
   - *Stage 1:* freeze the backbone and train only the new classification head (lr = 1e-3).
   - *Stage 2:* unfreeze the top ~30 layers (BatchNorm kept frozen) and fine-tune at lr = 1e-5.
7. **Training aids:** EarlyStopping, ReduceLROnPlateau and ModelCheckpoint, all monitoring validation loss.
8. **Evaluation:** metrics on the held-out test set, confusion matrices, ROC curves and an error analysis of misclassified images.

## Results

Fill in after running the notebook (the final cell of section 9 prints this table):

| Model                    | Accuracy | Precision | Recall | F1 |
|--------------------------|:--------:|:---------:|:------:|:--:|
| Baseline CNN             |    –     |     –     |   –    | –  |
| MobileNetV2 (fine-tuned) |    –     |     –     |   –    | –  |

Transfer learning typically reaches roughly 97–99% accuracy on this dataset, with the from-scratch CNN noticeably lower. Your numbers will vary with hardware, seed and epochs.

## Using the Trained Model

Predict on any image using the helper in the notebook:

```python
label, confidence = predict_image("my_pet.jpg")
print(label, confidence)
```

Or load the saved model elsewhere:

```python
import cv2, numpy as np
from tensorflow import keras

model = keras.models.load_model("cats_vs_dogs_mobilenetv2.keras")

img = cv2.cvtColor(cv2.imread("my_pet.jpg"), cv2.COLOR_BGR2RGB)
img = cv2.resize(img, (160, 160)).astype("float32")
prob = float(model.predict(img[None, ...])[0, 0])
print("dog" if prob >= 0.5 else "cat", prob)
```

> Preprocessing (MobileNetV2 scaling) is built into the saved model, so pass raw RGB pixel values in the 0–255 range.

## Possible Improvements

- Larger input size (224×224) or stronger backbones (EfficientNet, ResNet50)
- Test-time augmentation and model ensembling
- Grad-CAM heatmaps for explainability
- Export to TFLite / ONNX for mobile or edge deployment
- A small Gradio or Streamlit app for drag-and-drop predictions

## Troubleshooting

| Problem | Fix |
|---|---|
| `403 Forbidden` on Kaggle download | Accept the competition rules on the Kaggle dataset page |
| `kaggle: command not found` | `pip install kaggle` and confirm `kaggle.json` is in `~/.kaggle/` |
| Out-of-memory error | Lower `BATCH_SIZE` (e.g. 16) or `IMG_SIZE` |
| Very slow training | Use a GPU runtime (Colab: *Runtime → Change runtime type → GPU*) |

## Acknowledgements

- Dataset: [Kaggle Dogs vs. Cats](https://www.kaggle.com/c/dogs-vs-cats) (originally from Microsoft's Asirra dataset)
- Pre-trained weights: MobileNetV2 on ImageNet via `keras.applications`
