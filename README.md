# VisionAI Detector

**AI-Based Real-Time Image Classification and Detection System**

VisionAI Detector is an AI-powered real-time image classification and detection system. It uses a Convolutional Neural Network (CNN) model trained with TensorFlow to identify objects from live webcam input or uploaded images. The system supports end-to-end pipelines: data collection, augmentation, model training, and live inference with a configurable confidence threshold.

**One-line project description:** Real-time AI-based image classification and detection using a CNN on webcam streams and uploaded images.  
Build Status
Python Version
License: MIT

![Build Status](https://img.shields.io/badge/build-passing-brightgreen) ![Python Version](https://img.shields.io/badge/python-3.11-blue) ![License: MIT](https://img.shields.io/badge/License-MIT-green)

## Executive Summary

VisionAI Detector provides an intuitive interface for capturing live images from a webcam and classifying objects (e.g. Bottle, Book, Mobile, Pen, Mouse, Human, etc.) using a trained deep learning model. The backend is implemented in Python with TensorFlow/Keras, and the frontend is a Flask web app. Users can collect a custom dataset via webcam, apply data augmentations, train a CNN, and then perform live detection in a browser UI. A confidence-threshold mechanism (default 0.8) labels low-confidence results as “Unknown”. The project demonstrates the full machine learning workflow from data acquisition to deployment.

## Features

- **Live Webcam Capture & Detection:** Stream video from a webcam, display real-time object predictions.
- **Upload Image Prediction:** Classify any image file through the web UI.
- **Custom Dataset Collection:** Capture and save images per class via webcam for training.
- **Data Augmentation:** Automated image transformations (rotation, flip, blur, brightness, etc.) to expand the dataset.
- **CNN Model Training:** Train a convolutional neural network (e.g. using MobileNetV2 or custom CNN) on the dataset.
- **Confidence Threshold:** If the model’s confidence is below 0.80, output “Unknown” to reduce misclassifications.
- **Configuration File:** All major parameters (e.g. learning rate, batch size, epochs, threshold) can be set in `config.yaml`.
- **Modern Web UI:** Flask-based frontend with HTML/CSS/JS that shows live video feed and prediction results.

## Technologies & Versions

| Technology         | Version (Example) | Description                                                                           |
| ------------------ | ----------------- | ------------------------------------------------------------------------------------- |
| **Python**         | 3.9 – 3.11        | Core language, version 3.9+ recommended (TensorFlow 2.x supports 3.9–3.12).           |
| **TensorFlow**     | 2.x               | Deep learning framework for model training (`pip install tensorflow`).                |
| **OpenCV**         | 4.x               | Computer Vision library (`pip install opencv-python`) for image capture & processing. |
| **Flask**          | 2.x or 3.x        | Python web framework for the frontend. Run app with `flask run`.                      |
| **NumPy**          | 1.21+             | Numerical computations for image and data handling.                                   |
| **Albumentations** | 1.0+              | Data augmentation library for image transformations.                                  |
| **HTML/CSS/JS**    | —                 | Frontend web UI (templates, static files).                                            |

## Repository Structure

The project is organized into `backend/` and `frontend/` modules, with configuration and supporting files:

```
.
├── backend/                 # Backend source code and data
│   ├── config/             # Configuration files (config.yaml, etc.)
│   ├── data/               # Dataset directories
│   │   ├── raw/            # Raw captured images by class
│   │   └── processed/      # Augmented images by class
│   ├── models/             # Saved models
│   │   └── best/           # Best model checkpoint (e.g. best_model.h5)
│   ├── scripts/            # Utility scripts (dataset generation, etc.)
│   └── src/                # Python source code (trainer, predictor, capture, etc.)
│
├── frontend/               # Flask web application
│   ├── templates/         # HTML templates
│   ├── static/            # Static files (CSS, JS, images)
│   └── app.py             # Flask application entry point
│
├── .venv/                  # (Recommended) Python virtual environment directory
├── .vscode/                # (Optional) VS Code workspace settings
├── requirements.txt       # Python dependencies
└── README.md              # This README file
```

## Setup & Installation

1. **Clone the repository:**

   ```bash
   git clone https://github.com/<username>/visionai-detector.git
   cd visionai-detector
   ```

2. **Create and activate a virtual environment:**
   - **Windows:**
     ```bat
     python -m venv .venv
     .\.venv\Scripts\activate.bat
     ```
   - **macOS/Linux:**
     ```bash
     python3 -m venv .venv  # or `python -m venv .venv`
     source .venv/bin/activate  # POSIX activate script
     ```

3. **Install dependencies:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
   The `requirements.txt` should list key libraries (TensorFlow, OpenCV, Flask, Albumentations, etc.). You can also install core packages manually, for example:
   ```bash
   pip install tensorflow     # (or tensorflow-cpu)
   pip install opencv-python  # or opencv-contrib-python
   pip install flask
   pip install albumentations
   ```

## Configuration (`config.yaml`)

The project uses a YAML config file (`backend/config/config.yaml`) to store parameters. Example keys include:

| Key                    | Default       | Description                                                          |
| ---------------------- | ------------- | -------------------------------------------------------------------- |
| `input_size`           | 224           | Target size (pixels) for input images (width and height).            |
| `batch_size`           | _unspecified_ | Number of images per training batch.                                 |
| `epochs`               | _unspecified_ | Number of training epochs.                                           |
| `learning_rate`        | _unspecified_ | Learning rate for the optimizer.                                     |
| `confidence_threshold` | 0.8           | Probability threshold below which predictions are labeled “Unknown”. |
| `classes`              | _unspecified_ | List of class names (e.g. `["Bottle","Book","Pen","Human",...]`).    |
| `model_path`           | _unspecified_ | Path to save/load the trained model (e.g. `models/best_model.h5`).   |

_If any key or default is not specified above, please refer to the code or sample config file in `backend/config/`. Unspecified defaults mean they should be set by the user._

## Dataset & Folder Layout

- **Raw images:** Store captured training images in `backend/data/raw/<class_name>/`. Create one folder per class (e.g. `backend/data/raw/Bottle/`).
- **Processed images:** The `backend/data/processed/` directory will contain augmented images organized by class. Augmentations (flips, rotations, brightness, etc.) are automatically applied in the training pipeline.

Example structure:

```
backend/data/raw/
└── Cat/
    ├── cat1.jpg
    ├── cat2.jpg
    └── ...
backend/data/processed/
└── Cat/
    ├── cat1_aug1.jpg
    ├── cat1_aug2.jpg
    └── ...
```

Ensure you populate `raw/` with images for each class before training.

## Training the Model

Use the `trainer.py` script to train the CNN model on your dataset. You can configure hyperparameters via command-line arguments or the `config.yaml`. Key parameters include epochs, batch size, and input image size (default 224).

Example command:

```bash
cd backend/src
python trainer.py --epochs 10 --batch_size 32 --input_size 224
```

- **epochs:** Number of training iterations over the entire dataset.
- **batch_size:** Number of images per gradient update.
- **input_size:** Resize all images to this square size before feeding the model (e.g. 224).

_Defaults for these parameters are defined in `config.yaml` or within `trainer.py` if not provided._ The script will output training and validation accuracy/loss and save the best model to `backend/models/best/best_model.h5` by default.

## Inference and Live Detection

The repository provides several scripts for inference:

- **`run_capture.py`:** Launches the webcam capture interface. Use this to collect new images into your dataset (it should save frames to `backend/data/raw/<class>/` when you press a key).
- **`predictor.py`:** Predicts the class of a single image file. Example:
  ```bash
  python predictor.py --image path/to/image.jpg
  ```
  This loads the trained model and prints the predicted label and confidence.
- **`app.py` (Flask server):** Starts the web application for live detection. From the project root or the `frontend/` directory, run:
  ```bash
  flask run
  ```
  Since the entrypoint is `app.py`, Flask will auto-detect it. The server will start at `http://localhost:5000/`. Open this URL in a browser to see the live video feed and predictions. The UI will automatically use the model at `backend/models/best/best_model.h5`.

### Live Demo (Webcam)

When you run `flask run` and navigate to the UI, grant camera permission to the browser. The webcam stream will appear, and the system will overlay the predicted class label and confidence. By default, if the highest confidence is below the threshold (0.8), the label **Unknown** will be displayed. You can adjust the `confidence_threshold` in `config.yaml` as needed.

![Live Detection UI (placeholder)](/path/to/live_detection_screenshot.png)  
_Figure: Example of the live detection web interface (replace this placeholder with an actual screenshot)._

## Common Commands

- `python run_capture.py` – Capture images from webcam for the dataset.
- `python trainer.py` – Train the CNN model (include flags like `--epochs`, `--batch_size`).
- `python predictor.py --image IMAGE_PATH` – Run inference on a static image.
- `flask run` – Start the Flask web server (ensure `app.py` or `wsgi.py` is present).
- `deactivate` – Deactivate the Python virtual environment after use.

## Environment & Troubleshooting

- **Virtual Environment Issues:** Ensure the virtual environment is activated before installing or running scripts. If you see `ModuleNotFoundError`, check that `.venv/bin/activate` (Linux) or `Scripts\activate.bat` (Windows) was run.
- **Package Installation:** If `pip install` fails, upgrade pip (`pip install --upgrade pip`). TensorFlow requires pip ≥19.0. For OpenCV GUI functions, install `opencv-python` (for headless environments, use `opencv-python-headless`).
- **Camera Access Errors:** If the webcam cannot be opened (e.g. “cannot find camera”), ensure no other program is using it and grant browser permissions for the web UI.
- **Port In Use:** If Flask fails on port 5000, specify another port: `flask run --port 8080`.
- **Model Loading:** Ensure `backend/models/best/best_model.h5` exists after training. If not, rerun training.
- **Memory or GPU:** Training large models can be resource-intensive. If you encounter out-of-memory errors, try reducing batch size or use a smaller model.

## Contribution & License

This project is open-source under the MIT License. Contributions are welcome! To contribute:

1. Fork the repository on GitHub.
2. Create a new branch (e.g. `feature/my-feature`).
3. Commit your changes with clear messages.
4. Push to your fork and open a Pull Request.

```text
MIT License

Copyright (c) 2026 Your Name

Permission is hereby granted, free of charge, to any person obtaining a copy
...
```

(Add the full MIT License text as `LICENSE.md` or in the repo.)

## Badges

Include badges at the top of your README for build status, Python version, and license, for example:

```markdown
![Build Status](https://img.shields.io/badge/build-passing-brightgreen)
![Python Version](https://img.shields.io/badge/python-3.11-blue)
![License: MIT](https://img.shields.io/badge/License-MIT-green)
```

## Changelog

Maintain a simple changelog to document releases and updates, e.g.:

```markdown
## Changelog

- **1.0.0** - 2026-06-22: Initial release with full dataset capture, training pipeline, and live detection UI.
- **1.1.0** - 2026-07-01: Added MobileNetV2 model and improved data augmentation.
- **Unreleased**: List upcoming changes here.
```

## Short README Summary (for GitHub Listing)

VisionAI Detector is an AI-based image classification and detection project. It uses Python, TensorFlow, and OpenCV to train a CNN on a custom dataset and perform real-time object recognition from a webcam. The system includes data capture/augmentation, model training (`trainer.py`), and a Flask web app (`app.py`) for live predictions with configurable confidence thresholds.

_Instructions for running demos and adding screenshots:_ Use your OS’s screenshot tool (e.g., Snipping Tool on Windows, `Command+Shift+4` on macOS) to capture the UI and dataset layout. Replace the placeholder image links above (e.g. `/path/to/live_detection_screenshot.png`) with your actual screenshot file paths in the repository.
