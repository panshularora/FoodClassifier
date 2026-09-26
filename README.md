# Indian Food Classifier (ResNet-18 transfer learning + FastAPI)

A small learning project. A ResNet-18 pretrained on ImageNet, with a new classification head, labels photos of **20 dishes**: burger, butter naan, chai, chapati, chole bhature, dal makhani, dhokla, fried rice, idli, jalebi, kaathi rolls, kadai paneer, kulfi, masala dosa, momos, paani puri, pakode, pav bhaji, pizza, samosa. A FastAPI app serves the model with an HTML upload page.

## What was actually done
- **Model:** torchvision ResNet-18 (`IMAGENET1K_V1`). The backbone is frozen, and a new head (Linear 512→256, ReLU, Dropout 0.3, Linear 256→20) is trained with Adam (lr 1e-3).
- **Training:** in `food_classifier.ipynb`, run for **1 epoch** on a random 80/20 split of the dataset (images resized to 224×224, ImageNet normalisation, no augmentation).
- **Result:** the saved notebook output reports **77.27% validation accuracy after 1 epoch**. That is one run, with no fixed seed and no separate test set, so treat it as a rough baseline.
- **Serving:** `app.py` loads `indian_food_classifier.pth` and exposes `POST /predict/`. `static/` holds the upload page.

This uses PyTorch only. There is no TensorFlow version.

## Run
```bash
pip install -r requirements.txt
uvicorn app:app --reload
# open http://127.0.0.1:8000/
```
Endpoints: `POST /predict/` (multipart `file`), returns `{"predicted_class": ...}`; `GET /health`; the upload page is at `/`.

> Earlier versions mounted the static page at `/` *before* declaring `/predict/`. The mount caught every path, so predictions failed with 405. `app.py` now mounts the page last. I reproduced both the bug and the fix with a minimal FastAPI app.

## Repo notes
- `static/index.html` posts to the hard-coded `http://127.0.0.1:8000/predict`. Use the relative path `/predict/` before deploying anywhere.
- `dataset/` (6,271 files) and the 45 MB `.pth` are committed, which makes the repo very large. Moving them to Git LFS, a release asset, or a download script would shrink it (this needs a history rewrite, so it is optional).
- The dataset path in the notebook is a local Windows path. Change `DATA_DIR` before re-running.

## Next steps
Train for more epochs with augmentation and a fixed seed; unfreeze the last block; report per-class accuracy and a confusion matrix on a held-out test split.

## Stack
Python, PyTorch, torchvision, FastAPI, Pillow, HTML/CSS/JS.
