# 🥚 Egg Detection System using Deep Learning and YOLOv11n

A deep-learning object detection system that **locates and counts eggs** in images, videos and live camera streams. A COCO-pretrained **YOLOv11n** convolutional neural network is fine-tuned on a Kaggle egg dataset (transfer learning), then used to draw bounding boxes, confidence scores and the total egg count.

## Objectives

- Build a single-class (`0: egg`) object detector with YOLOv11n.
- Download and prepare a Kaggle dataset programmatically in YOLO format.
- Fine-tune pretrained weights, with GPU auto-detection, early stopping and checkpointing.
- Evaluate with Precision, Recall, mAP@50, mAP@50-95, confusion matrix, PR and F1 curves, and egg-count accuracy.
- Provide prediction for a single image, many images, video and webcam, with an adjustable confidence threshold.

## Dataset Source

The data comes from **Kaggle**, downloaded via the official Kaggle API. The dataset is selected by one setting, `KAGGLE_DATASET` in `src/utils.py` (or the `EGG_KAGGLE_DATASET` environment variable):

```bash
python src/utils.py search --term "egg detection"      # list candidate datasets
export EGG_KAGGLE_DATASET="owner/dataset-slug"          # choose one (Windows: set ...)
```

Choose a dataset that has **YOLO-format `.txt` annotations** (or YOLO-segmentation polygons, which are converted to boxes). Always check the dataset's licence before reuse and cite it in your report.

### Configure `kaggle.json` securely

1. Kaggle → profile picture → **Settings → API → Create New Token** (downloads `kaggle.json`).
2. Move it to `~/.kaggle/kaggle.json` and restrict access:
   ```bash
   mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
   ```
   (Windows: `C:\Users\<you>\.kaggle\kaggle.json`.)
3. Or use environment variables: `KAGGLE_USERNAME` and `KAGGLE_KEY`.

## Training Procedure

1. Load pretrained `yolo11n.pt` (COCO). Its convolutional filters already encode general visual features.
2. Fine-tune on the egg dataset (**transfer learning**) with the Ultralytics training pipeline, which includes built-in augmentation (mosaic, flips, HSV colour jitter, scaling).
3. Monitor validation metrics every epoch; **early stopping** ends training when they stop improving.
4. `best.pt` and `last.pt` checkpoints are saved to `runs/egg_yolo11n/weights/`; the best model is copied to `models/egg_yolo11n_best.pt`.

## Results

> Results depend on the Kaggle dataset you choose and your hardware, so **run the project and fill in your own numbers** (printed by `python src/evaluate.py`, saved in `runs/eval_test/` and `outputs/`).

| Metric (test set) | Value |
|---|---|
| Precision | 0.9492 |
| Recall | 0.9695 |
| mAP@50 | 0.9788 |
| mAP@50-95 | 0.7194 |
| Count MAE (eggs / image) | 11.0000 |
| Count exact-match | 0.0000 |

<img width="3000" height="2250" alt="confusion_matrix" src="https://github.com/user-attachments/assets/2ab95554-31e7-416d-a139-43859007a542" />

## Image / Video / Webcam Prediction

Results are saved under `outputs/images/`, `outputs/videos/` and `outputs/webcam/`.

## 13. Example Output

Each result shows the original and the annotated image side by side. Every egg gets a box labelled `egg 0.87`, and the frame shows the banner:

```text
Total Eggs Detected: 12(or any number)
```

<img width="1680" height="720" alt="Eggs-On-A-Conveyor-Stock-Video_mp4-0017_jpg rf ab13881dce0942f4a3d36c470f8ade74_00000_report" src="https://github.com/user-attachments/assets/d9cee29a-be88-479a-b470-b6f8b5409522" />



