import numpy as np
from sklearn.ensemble import RandomForestClassifier

from model_pipeline import train_model, evaluate_model


def test_train_model():
    X_train = np.array([
        [25, 1],
        [35, 0],
        [45, 1],
        [20, 0]
    ])

    y_train = np.array([0, 1, 1, 0])

    model = train_model(X_train, y_train)

    assert isinstance(model, RandomForestClassifier)


def test_evaluate_model():
    X_train = np.array([
        [25, 1],
        [35, 0],
        [45, 1],
        [20, 0]
    ])

    y_train = np.array([0, 1, 1, 0])

    model = train_model(X_train, y_train)

    accuracy, matrix = evaluate_model(
        model,
        X_train,
        y_train
    )

    assert 0 <= accuracy <= 1
    assert matrix.shape == (2, 2)
