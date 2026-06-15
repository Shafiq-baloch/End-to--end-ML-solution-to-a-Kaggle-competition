# Titanic ML Pipeline – Day 10 Internship Project

## 🚀 Project Overview

This project is a complete end-to-end machine learning pipeline built on the Kaggle Titanic dataset. It covers data preprocessing, feature engineering, model training, evaluation, and final Kaggle submission.

The goal was to simulate a real-world ML workflow.

---

## 📊 Dataset

- Kaggle Titanic Competition
- Train: 891 samples
- Test: 418 samples
- Target: Survived (0/1)

---

## 🧠 Features Engineered

- FamilySize
- FarePerPerson
- Fare_log
- Age * Pclass
- Title extraction from Name

---

## ⚙️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- LightGBM

---

## 🤖 Models

- XGBoost Classifier (primary model)
- LightGBM Classifier (comparison)
- Voting Ensemble (experimental)

---

## 📈 Evaluation Strategy

- Train-validation split
- Stratified K-Fold Cross Validation

---

## 🏆 Results

| Model | Accuracy |
|------|----------|
| XGBoost | ~0.80 |
| LightGBM | ~0.78 |
| Ensemble | ~0.79 |
| Kaggle Score | **0.77273** |

---

## 📤 Submission

Final predictions submitted to Kaggle:

`submission_final.csv`

---

## 📚 Key Learnings

- Feature engineering is more important than model complexity
- Ensemble methods do not always improve results
- Validation strategy impacts model performance significantly
- Kaggle score ≠ validation score
- Clean pipeline design is critical in ML projects

---

## 🚀 How to Run

```bash
pip install -r requirements.txt
python src/day10_kaggle_pipeline.py
