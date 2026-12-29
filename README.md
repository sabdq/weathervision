# WeatherVision AI

**Reproducible Weather Image Classification Using Local `InceptionNeXt-Atto` Embeddings and Containerized Streamlit Deployment**

[[![Docker Hub](https://shields.io)](https://docker.com) ](https://hub.docker.com/repository/docker/sabdulaq/weathervision/general)

## Overview
**WeatherVision AI** is an end-to-end computer vision pipeline that bridges visual prototyping in **Orange Data Mining (v3.41.0)** with reproducible, headless container deployment. Three public Kaggle weather datasets were deduplicated using cryptographic **SHA-256** and perceptual **dHash** (`Hamming distance = 0`), yielding **1,098 unique images** across four classes (`cloudy`, `rain`, `shine`, `sunrise`) split 80/20 into training ($n = 879$) and testing ($n = 219$).

## Key Results
* **Feature Extractor:** `inceptionnext_atto-local` (960 continuous features, `n0`–`n959`)
* **Classifier:** L2-regularized Logistic Regression (`C = 1.0`, `solver = lbfgs`, `tol = 0.0001`)
* **5-Fold Stratified CV ($n = 879$):** `AUC = 0.999`, `CA = 97.4%` (`856/879`), `F1 = 0.974`, `MCC = 0.965`
* **Held-Out Test Set ($n = 219$):** `AUC = 0.998`, `CA = 97.26%` (`213/219` matched, `6/219` mismatched), `F1 = 0.972`, `MCC = 0.964`

## Quick Start (Docker)
```bash
docker pull sabdulaq/weathervision:1.0.1
docker run -d --name weathervision -p 8501:8501 sabdulaq/weathervision:1.0.1
```
Open `http://localhost:8501` in your browser.

## Repository Structure
* `app.py` — Streamlit web interface with headless `AnyQt` / `Orange.canvas` runtime stubs
* `Dockerfile` & `requirements.txt` — Reproducible `python:3.14-slim` container build
* `scripts/prepare_weather_data.ps1` — Archive extraction, SHA-256/dHash deduplication, and 80/20 stratified split
* `models/weather_logreg_v1.pkcls` — Serialized Orange Logistic Regression model (`SHA-256: 0d36e559678fcb89ea3939bdbab7895bf08a8421ed1d7303124e724f1e9374cf`)
* `evaluation/test_predictions_n219.csv` — Held-out test set embeddings, class probabilities, and error flags ($n = 219$)

## Authors
* **Shahd Abdulhaq** — Department of Artificial Intelligence, Faculty of Graduate Studies, An-Najah National University (`s12658743@stu.najah.edu`)
* **Mohammad Mahmoud Abu Omar** — Faculty of Graduate Studies, An-Najah National University
