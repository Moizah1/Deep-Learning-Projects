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

