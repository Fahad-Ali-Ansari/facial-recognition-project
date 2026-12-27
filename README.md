# End-to-End Facial Recognition System on LFW

A face recognition system built from scratch: a Siamese network trained with triplet loss on LFW, served with FastAPI, with a web frontend for images, video files and a live webcam.

## Folder structure

```
backend/main.py                    FastAPI server
frontend/                          index.html, app.js, style.css
Facial_Recognition_Project.ipynb   data exploration, triplets, training
model.py                           network and preprocessing
test.py                            verification and identification tests
face_model.pth                     trained weights
config.json                        identification method and threshold
split.json                         train / validation / test identities
Results/                           plots
requirements.txt
```

## Install (Windows, Command Prompt)

Requirements: Python 3.14 and Git.

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Dataset

[LFW on Kaggle](https://www.kaggle.com/datasets/jessicali9530/lfw-dataset): 13,233 images of 5,749 people, all 250x250. It is not included in this repository.

## Train

Open the notebook in Google Colab, select a T4 GPU and run the cells in order. Training saves `face_model.pth`.

## Test

Unzip LFW into `data/`, then run:

```
python test.py data
```

This rewrites `config.json` and saves the plots in the current folder.

## Run the app

```
uvicorn backend.main:app
```

Open http://127.0.0.1:8000. An internet connection is needed to load Bootstrap, Tailwind and jQuery. Enrol people in the "Enrol / Gallery" tab before recognising them.

## Method

- **Split:** by identity, 70% / 15% / 15% (4,024 / 862 / 863 people), seed 42.
- **Preprocessing:** OpenCV Haar face detection, crop, resize to 112x112, scale to -1..1.
- **Network:** own CNN with 4 residual blocks, 128-dimensional normalised embedding.
- **Training:** own triplet loss, margin 0.2, Adam (lr 0.001), 30 epochs, semi-hard mining.
- **Identification:** nearest neighbour; faces beyond the threshold are "Unknown".
- **Stabilising:** the webcam needs a name in 4 of the last 5 results, and both webcam and video hold a recognised name briefly while the head turns.
- **Guided enrolment:** the webcam captures five poses (straight, left, right, up, down), one click each, and saves a photo only when exactly one face is found.

## Results

Mining comparison (5 epochs, validation AUC):

| Easy | Semi-hard | Hard |
|------|-----------|------|
| 0.745 | 0.821 | 0.801 |

| Metric | Value |
|--------|-------|
| Best validation AUC (30 epochs) | 0.917 |
| Test verification accuracy (threshold 1.10) | 84.3% |
| Test verification AUC | 0.919 |
| Test identification, known correct (threshold 0.48) | 27.0% |
| Test identification, unknown rejected | 81.1% |

Plots are in `Results/`.

## Limitations

- Identification across a large gallery is weak, because the model is trained from scratch on a small, imbalanced dataset.
- Recognition is sensitive to lighting and pose, so enrol several varied photos per person.
- Possible improvements: face alignment, stronger augmentation and longer training.
