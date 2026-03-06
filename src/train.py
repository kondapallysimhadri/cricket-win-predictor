import joblib
import pandas as pd
from model import build_model
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

X = pd.read_csv("data/processed/features.csv")
y = pd.read_csv("data/processed/target.csv")

y = y.values.ravel()


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = build_model()

model.fit(X_train, y_train)


predictions = model.predict(X_test)


error = mean_absolute_error(y_test, predictions)
print("Mean Absolute Error:", error)


joblib.dump(model, "models/cricket_win_predictor_model.pkl")

print("Model saved successfully!")
