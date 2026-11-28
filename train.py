"""Train two RandomForest models, log them to MLflow (Dagshub) and register the best one.

Auth (no browser prompt, works locally and in CI):
    export MLFLOW_TRACKING_URI=https://dagshub.com/<owner>/<repo>.mlflow
    export MLFLOW_TRACKING_USERNAME=<dagshub username>
    export MLFLOW_TRACKING_PASSWORD=<dagshub access token>
"""
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

EXPERIMENT_NAME = "RandomForest_V1.0.1"
REGISTERED_MODEL_NAME = "digits-random-forest"

data = load_digits()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42
)


def train_and_log_model(n_estimators: int, max_depth: int, run_name: str):
    with mlflow.start_run(run_name=run_name) as run:
        model = RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth, random_state=42
        )
        model.fit(X_train, y_train)
        accuracy = accuracy_score(y_test, model.predict(X_test))

        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_metric("accuracy", accuracy)
        mlflow.sklearn.log_model(model, artifact_path="model")

        print(f"{run_name}: n_estimators={n_estimators}, "
              f"max_depth={max_depth}, accuracy={accuracy:.4f}")
        return run.info.run_id, accuracy


if __name__ == "__main__":
    mlflow.set_experiment(EXPERIMENT_NAME)

    results = [
        train_and_log_model(20, 5, "random_forest_model_run_1"),
        train_and_log_model(100, 10, "random_forest_model_run_2"),
    ]

    best_run_id, best_acc = max(results, key=lambda r: r[1])
    mv = mlflow.register_model(f"runs:/{best_run_id}/model", REGISTERED_MODEL_NAME)
    print(f"Registered '{REGISTERED_MODEL_NAME}' version {mv.version} "
          f"(accuracy={best_acc:.4f})")
