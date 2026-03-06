import pandas as pd
import joblib
from sklearn.metrics import classification_report

X_test = pd.read_csv("/Users/apple/Library/Mobile Documents/com~apple~CloudDocs/Desktop/SURETEST/cricket-win-predictor/data/processed/features.csv")
y_test = pd.read_csv("/Users/apple/Library/Mobile Documents/com~apple~CloudDocs/Desktop/SURETEST/cricket-win-predictor/data/processed/target.csv")

model = joblib.load("cricket_win_predictor_model.pkl")

preds = model.predict(X_test)

print(classification_report(y_test, preds))
