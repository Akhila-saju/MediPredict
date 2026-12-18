# MediPredict – AI-Powered Disease Prediction System

## Project Overview

MediPredict is a machine learning-based web application that predicts possible diseases based on user-selected symptoms. It provides a predicted disease, model confidence score, and a brief description of the predicted disease through a user-friendly web interface.

## Features

- Symptom selection and search.
- Disease prediction using Machine Learning.
- Model confidence score.
- Disease descriptions.
- User-friendly web interface.
- Clear button to reset selected symptoms.

## Technologies Used

- Python
- Flask
- Pandas
- NumPy
- Scikit-learn
- HTML
- CSS
- JavaScript
- Joblib

## Machine Learning Algorithms

The following algorithms are implemented and compared:

- Decision Tree
- Random Forest
- Naive Bayes

The best-performing algorithm is selected based on cross-validation accuracy.

## Model Performance

The selected Random Forest model achieved **98.36% accuracy** on the project's held-out dataset split.

This is a dataset-specific result and should not be interpreted as real-world medical or clinical accuracy.

## Project Structure

```text
MediPredict/
│
├── dataset/
│   ├── Training.csv
│   └── Testing.csv
│
├── templates/
│   └── index.html
│
├── train_model.py
├── web_app.py
├── disease_model.pkl
├── symptom_columns.pkl
├── model_accuracy.pkl
├── model_name.pkl
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Akhila-saju/MediPredict.git
```

### 2. Open the Project Folder

```bash
cd MediPredict
```

### 3. Install Required Libraries

```bash
pip install -r requirements.txt
```

### 4. Run the Flask Application

```bash
python web_app.py
```

### 5. Open in Browser

Visit:

```text
http://127.0.0.1:5000
```

The MediPredict website will open in your browser.

## Model Training

To retrain the machine learning models, run:

```bash
python train_model.py
```

The best-performing model and its related information will be saved automatically.

## Disclaimer

MediPredict is developed for educational purposes only. Its predictions and confidence scores are based on the dataset and are not medical diagnoses or clinically validated probabilities. Always consult a qualified healthcare professional for medical advice.

## Author

**Akhila Saju**

GitHub: https://github.com/Akhila-saju
