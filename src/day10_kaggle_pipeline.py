import pandas as pd
import numpy as np

from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
from sklearn.base import clone
import os

# =====================================================
# LOAD DATA
# =====================================================

train_df = pd.read_csv("data/train.csv")
test_df = pd.read_csv("data/test.csv")

print("=" * 50)
print("TRAIN SHAPE:", train_df.shape)
print("TEST SHAPE:", test_df.shape)
print("=" * 50)

# =====================================================
# COMBINE DATA
# =====================================================

full_data = pd.concat(
    [train_df.drop("Survived", axis=1), test_df],
    axis=0,
    ignore_index=True
)

# =====================================================
# MISSING VALUES (SAFE)
# =====================================================

full_data["Age"] = full_data["Age"].fillna(full_data["Age"].median())
full_data["Fare"] = full_data["Fare"].fillna(full_data["Fare"].median())
full_data["Embarked"] = full_data["Embarked"].fillna(full_data["Embarked"].mode()[0])

# =====================================================
# FEATURE ENGINEERING
# =====================================================

# Sex encoding
full_data["Sex"] = full_data["Sex"].map({"male": 0, "female": 1})

# Title extraction
full_data["Title"] = full_data["Name"].str.extract(r" ([A-Za-z]+)\.", expand=False)

full_data["Title"] = full_data["Title"].replace(
    ['Lady','Countess','Capt','Col','Don','Dr','Major','Rev','Sir','Jonkheer','Dona'],
    "Rare"
)

full_data["Title"] = full_data["Title"].replace({
    "Mlle": "Miss",
    "Ms": "Miss",
    "Mme": "Mrs"
})

# Family features
full_data["FamilySize"] = full_data["SibSp"] + full_data["Parch"] + 1

# Engineered features
full_data["Fare_log"] = np.log1p(full_data["Fare"])
full_data["FarePerPerson"] = full_data["Fare"] / full_data["FamilySize"]
full_data["Age*Class"] = full_data["Age"] * full_data["Pclass"]

# One-hot encoding
full_data = pd.get_dummies(full_data, columns=["Embarked", "Title"], drop_first=True)

# =====================================================
# DROP UNUSED COLUMNS
# =====================================================

full_data.drop(columns=["Name", "Ticket", "Cabin"], inplace=True)

# =====================================================
# SPLIT BACK
# =====================================================

X = full_data.iloc[:len(train_df)]
X_test = full_data.iloc[len(train_df):]
y = train_df["Survived"]

print("\nFINAL FEATURE SHAPE:", X.shape)

# =====================================================
# MODEL
# =====================================================

model = XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric="logloss"
)

# =====================================================
# OPTIONAL CROSS VALIDATION
# =====================================================

print("\nRunning Cross Validation...")

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cv_scores = []

for train_idx, val_idx in skf.split(X, y):

    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

    m = clone(model)
    m.fit(X_train, y_train)

    preds = m.predict(X_val)

    cv_scores.append(accuracy_score(y_val, preds))

print("CV Mean Accuracy:", np.mean(cv_scores))

# =====================================================
# FINAL TRAINING
# =====================================================

print("\nTraining final model...")
model.fit(X, y)

# =====================================================
# PROBABILITY PREDICTION (IMPORTANT UPGRADE)
# =====================================================

probs = model.predict_proba(X_test)[:, 1]

# =====================================================
# THRESHOLD TUNING
# =====================================================

threshold = 0.47   # you can try 0.5 or 0.48 too

predictions = (probs > threshold).astype(int)

print("\nSample predictions:", predictions[:5])

# =====================================================
# SUBMISSION FILE (SAFE SAVE)
# =====================================================

submission = pd.DataFrame({
    "PassengerId": test_df["PassengerId"],
    "Survived": predictions
})

output_path = os.path.join(os.getcwd(), "submission_final.csv")
submission.to_csv(output_path, index=False)

print("\n✅ submission_final.csv CREATED SUCCESSFULLY")
print("Saved at:", output_path)