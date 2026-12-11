# Bird Species Classification Using Deep Learning

An image-based bird species classification system developed using **Python, TensorFlow, MobileNetV2 and Streamlit**.

## Live Application

[![Open App](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?logo=streamlit&logoColor=white)](https://birdspecies-classification-eifs8y28zndisjjsqv6mwi.streamlit.app/))

**Try the application:** Upload a bird image and get its predicted species with a confidence score.



**Try the application:** Upload a bird image and get its predicted species with a confidence score.

## Project Overview

This project uses deep learning and transfer learning to identify bird species from uploaded images. The trained model analyzes an image and predicts the corresponding bird species along with its confidence score.

## Features

- Image upload and classification
- Supports 20 bird species
- MobileNetV2 transfer learning
- Prediction confidence score
- Top 3 prediction results
- Interactive Streamlit web interface
- Dark forest-green user interface

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| TensorFlow | Deep learning framework |
| Keras | Model development |
| MobileNetV2 | Transfer learning |
| NumPy | Numerical operations |
| Pillow | Image processing |
| Streamlit | Web application |

## Project Structure

```text
BirdSpecies-Classification/
│
├── app.py
├── train_model.py
├── train_transfer.py
├── evaluate_model.py
├── debug_prediction.py
├── birdspecies.ipynb
├── requirements.txt
├── README.md
├── .gitignore
│
└── models/
    └── class_names.json
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/adhithyabalan/BirdSpecies-Classification.git
```

### 2. Navigate to the project folder

```bash
cd BirdSpecies-Classification
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

Windows:

```bash
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

## Model Setup

The trained `.keras` model files are not included in this repository.

Place the trained model at:

```text
models/best_transfer_model.keras
```

Also ensure that `models/class_names.json` is available.

## Run the Application

Start the Streamlit application using:

```bash
python -m streamlit run app.py
```

Upload a bird image to view the predicted species and confidence score.

## Model Architecture

This project uses MobileNetV2 with transfer learning for bird species classification.

The model processes input images and generates predictions across 20 bird species.

## Project Objective

The main objective is to explore deep learning techniques for image classification and develop an interactive application that demonstrates automated bird species identification.

## Author

**Adhithyabalan**

Bird Species Classification Project


## Application Screenshots

### 1. Home Page

![Bird Species Classification - Home Page](screenshots/home.png)

### 2. Image Upload

![Image Upload](screenshots/upload.png)

### 3. Prediction Result

![Prediction Result](screenshots/prediction.png)

### 4. Project Interface

![Project Interface](screenshots/project_interface.png)
