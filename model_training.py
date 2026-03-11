from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import pandas as pd


def train_model(df):

    df["date"] = pd.to_datetime(df["date"])

    df["day"] = df["date"].dt.dayofyear
    df["month"] = df["date"].dt.month

    # Encode categorical variables
    df = pd.get_dummies(df, columns=["product","region"])

    X = df.drop(columns=["quantity","date"])
    y = df["quantity"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    score = r2_score(y_test, predictions)

    print("\nModel trained successfully")
    print("Model Accuracy (R² Score):", round(score,2))

    return model, y_test, predictions