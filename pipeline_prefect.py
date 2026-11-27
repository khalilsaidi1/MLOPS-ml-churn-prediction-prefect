import argparse
import subprocess
import sys

from prefect import flow, task

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)

# ==========================================
# TASK 1: Install dependencies
# ==========================================


@task(name="Install Dependencies")
def install_dependencies():
    print("\nInstalling dependencies...")

    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], check=True
    )

    print("Dependencies installed successfully!")


# ==========================================
# TASK 2: Prepare data
# ==========================================


@task(name="Prepare Data")
def prepare_data_task(data_path):
    print("\nPreparing data...")

    return prepare_data(data_path)


# ==========================================
# TASK 3: Train model
# ==========================================


@task(name="Train Model")
def train_model_task(X_train, y_train):
    print("\nTraining model...")

    return train_model(X_train, y_train)


# ==========================================
# TASK 4: Save model
# ==========================================


@task(name="Save Model")
def save_model_task(model, model_path):
    print("\nSaving model...")

    save_model(model, model_path)

    return model_path


# ==========================================
# TASK 5: Load model
# ==========================================


@task(name="Load Model")
def load_model_task(model_path):
    print("\nLoading model...")

    return load_model(model_path)


# ==========================================
# TASK 6: Evaluate model
# ==========================================


@task(name="Evaluate Model")
def evaluate_model_task(model, X_test, y_test):
    print("\nEvaluating model...")

    return evaluate_model(model, X_test, y_test)


# ==========================================
# TASK 7: Format code with Black
# ==========================================


@task(name="Format Code")
def format_code():
    print("\nFormatting code with Black...")

    subprocess.run(
        [
            sys.executable,
            "-m",
            "black",
            "model_pipeline.py",
            "main.py",
            "pipeline_prefect.py",
        ],
        check=True,
    )


# ==========================================
# TASK 8: Check code quality with Pylint
# ==========================================


@task(name="Check Code Quality")
def check_code_quality():
    print("\nChecking code quality with Pylint...")

    subprocess.run(
        [
            sys.executable,
            "-m",
            "pylint",
            "--disable=C0114,C0116,C0103,W0612",
            "model_pipeline.py",
            "main.py",
            "pipeline_prefect.py",
        ],
        check=True,
    )


# ==========================================
# TASK 9: Security scan with Bandit
# ==========================================


@task(name="Security Scan")
def security_scan():
    print("\nScanning code with Bandit...")

    subprocess.run(
        [
            sys.executable,
            "-m",
            "bandit",
            "--skip",
            "B404,B603",
            "model_pipeline.py",
            "main.py",
            "pipeline_prefect.py",
        ],
        check=True,
    )


# ==========================================
# TASK 10: Run unit tests
# ==========================================


@task(name="Run Unit Tests")
def run_unit_tests():
    print("\nRunning unit tests...")

    subprocess.run(
        [sys.executable, "-m", "pytest", "-v", "test_model_pipeline.py"], check=True
    )


# ==========================================
# FLOW 1: All pipeline
# ==========================================


@flow(name="all")
def all_flow(data_path="Churn_Modelling.csv", model_path="classifier.joblib"):
    install_dependencies()

    # Code verification tasks
    format_code()
    check_code_quality()
    security_scan()
    run_unit_tests()

    # Machine learning pipeline
    X_train, X_test, y_train, y_test = prepare_data_task(data_path)

    model = train_model_task(X_train, y_train)

    save_model_task(model, model_path)

    evaluate_model_task(model, X_test, y_test)

    print("\nAll pipeline steps completed successfully!")


# ==========================================
# FLOW 2: Train model
# ==========================================


@flow(name="train")
def train_flow(data_path="Churn_Modelling.csv"):

    install_dependencies()

    X_train, X_test, y_train, y_test = prepare_data_task(data_path)

    model = train_model_task(X_train, y_train)

    print("\nTraining flow completed successfully!")


# ==========================================
# FLOW 3: Evaluate model
# ==========================================


@flow(name="evaluate")
def evaluate_flow(data_path="Churn_Modelling.csv", model_path="classifier.joblib"):

    install_dependencies()

    X_train, X_test, y_train, y_test = prepare_data_task(data_path)

    model = load_model_task(model_path)

    evaluate_model_task(model, X_test, y_test)

    print("\nEvaluation flow completed successfully!")


# ==========================================
# FLOW 4: Code verification
# ==========================================


@flow(name="code")
def code_flow():

    install_dependencies()

    format_code()

    check_code_quality()

    security_scan()

    run_unit_tests()

    print("\nCode verification completed successfully!")


# ==========================================
# MAIN: Select the flow
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Prefect Machine Learning Pipeline")

    parser.add_argument(
        "--flow",
        choices=["all", "train", "evaluate", "code"],
        default="all",
        help="Select the flow to execute",
    )

    args = parser.parse_args()

    if args.flow == "all":
        all_flow()

    elif args.flow == "train":
        train_flow()

    elif args.flow == "evaluate":
        evaluate_flow()

    elif args.flow == "code":
        code_flow()
