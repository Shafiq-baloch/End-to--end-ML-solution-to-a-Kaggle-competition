import optuna
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pandas as pd

# Load data
train_df = pd.read_csv("data/train.csv")

# (reuse your same feature engineering here OR import from main script)
# For simplicity: assume X, y already prepared like your pipeline

# QUICK REBUILD (same logic as your script)
full_data = train_df.copy()

full_data["Age"] = full_data["Age"].fillna(full_data["Age"].median())
full_data["Embarked"] = full_data["Embarked"].fillna(full_data["Embarked"].mode()[0])

full_data["Sex"] = full_data["Sex"].map({"male":0, "female":1})

full_data = pd.get_dummies(full_data, columns=["Embarked"], drop_first=True)

X = full_data.drop(["Survived", "Name", "Ticket", "Cabin", "PassengerId"], axis=1)
y = full_data["Survived"]

X_train, X_valid, y_train, y_valid = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

def objective(trial):

    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 600),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "eval_metric": "logloss",
        "random_state": 42
    }

    model = xgb.XGBClassifier(**params)
    model.fit(X_train, y_train)

    preds = model.predict(X_valid)
    acc = accuracy_score(y_valid, preds)

    return acc

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=30)

print("Best Params:", study.best_params)
print("Best Score:", study.best_value)