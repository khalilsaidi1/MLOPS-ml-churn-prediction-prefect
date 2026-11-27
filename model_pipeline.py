import pandas as pd
import joblib

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix


def prepare_data(data_path):
    """Load, preprocess and split the customer churn dataset."""

    df = pd.read_csv(data_path)

    # Encode Gender
    encoder = LabelEncoder()
    df["Gender"] = encoder.fit_transform(df["Gender"])

    # Remove unnecessary columns
    df = df.drop(["Surname", "Geography"], axis=1)

    # Separate features and target
    X = df.drop(["Exited"], axis=1)
    y = df["Exited"]

    # Remove identification columns
    X = X.drop(["RowNumber", "CustomerId"], axis=1)

    # Split the dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1
    )

    return X_train, X_test, y_train, y_test


def train_model(X_train, y_train):
    """Train the Random Forest model."""

    model = RandomForestClassifier(n_estimators=100, random_state=42)

    model.fit(X_train, y_train)

    return model


def evaluate_model(model, X_test, y_test):
    """Evaluate the model using accuracy and confusion matrix."""

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    matrix = confusion_matrix(y_test, y_pred)

    print("Accuracy score:", accuracy * 100)
    print("Confusion Matrix:")
    print(matrix)

    return accuracy, matrix


def save_model(model, filename="classifier.joblib"):
    """Save the trained model using Joblib."""

    joblib.dump(model, filename)
    print("Model saved successfully!")


def load_model(filename="classifier.joblib"):
    """Load a previously saved model."""

    model = joblib.load(filename)
    print("Model loaded successfully!")

    return model
