import argparse

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)


def main():
    parser = argparse.ArgumentParser(description="Customer Churn Prediction Pipeline")

    parser.add_argument(
        "--data", default="Churn_Modelling.csv", help="Path to the dataset"
    )

    parser.add_argument(
        "--model", default="classifier.joblib", help="Path to save or load the model"
    )

    args = parser.parse_args()

    # Step 1: Prepare the data
    print("\n1. Preparing data...")
    X_train, X_test, y_train, y_test = prepare_data(args.data)

    # Step 2: Train the model
    print("\n2. Training model...")
    model = train_model(X_train, y_train)

    # Step 3: Evaluate the model
    print("\n3. Evaluating model...")
    evaluate_model(model, X_test, y_test)

    # Step 4: Save the model
    print("\n4. Saving model...")
    save_model(model, args.model)

    # Step 5: Load the model
    print("\n5. Loading model...")
    loaded_model = load_model(args.model)

    print("\nPipeline completed successfully!")


if __name__ == "__main__":
    main()
