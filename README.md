# Skin Cancer Classification Using CNN

**Medical Image Processing | Individual Capstone Project**

## Project Overview

Skin Cancer Classification Using CNN is a deep learning project that classifies dermoscopic skin lesion images into seven different categories using a custom Convolutional Neural Network (CNN).

The model is developed using TensorFlow and Keras and trained on the HAM10000 dataset containing 10,015 dermoscopic images. A Streamlit web application provides an interactive interface where users can upload skin lesion images and view predicted categories along with classification scores.

## Project Information

| Detail | Description |
|---|---|
| Project Name | Skin Cancer Classification Using CNN |
| Developer | Vikram Enugala |
| Batch | J023 |
| Organization | SkillIT Academy |
| Program | Data Science & Data Analytics |
| Model | Custom CNN V5 |
| Dataset | HAM10000 |
| Input Image Size | 128 × 128 × 3 |
| Classification Classes | 7 |

## Dataset

The project uses the HAM10000 (Human Against Machine with 10,000 training images) dataset, containing 10,015 dermoscopic images.

**Classification Categories**

| Class | Description |
|---|---|
| MEL | Melanoma |
| NV | Melanocytic Nevi |
| BCC | Basal Cell Carcinoma |
| AKIEC | Actinic Keratoses |
| BKL | Benign Keratosis-like Lesions |
| DF | Dermatofibroma |
| VASC | Vascular Lesions |

**Dataset source:** https://doi.org/10.7910/DVN/DBW86T

Download the dataset separately. The image files are not included in this GitHub repository because of their size.

## Technologies Used

- Python
- TensorFlow and Keras
- NumPy and Pandas
- Scikit-learn
- Matplotlib
- Streamlit
- Pillow
- Jupyter Notebook

## Model Performance

The final CNN V5 model achieved the following reported results on the test dataset:

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | 78.98% |
| Macro F1-Score | 0.5335 |
| Weighted F1-Score | 0.7717 |
| Test Loss | 0.0801353 |

The model predicts one of seven skin lesion categories. Performance varies across classes, particularly because of class imbalance.

## Project Structure

```text
Skin_Cancer_Classification/
│
├── Models/
│   ├── skin_cancer_cnn_v5_final.keras
│   └── class_mapping.json
│
├── Results/
│   ├── EDA/
│   ├── Training_History/
│   ├── cnn_v5