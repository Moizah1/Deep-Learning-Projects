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

