import mlflow
from sklearn.metrics import  classification_report
from sklearn.model_selection import train_test_split
from mlflow.models import infer_signature
from src.data_pipeline.data_models import AvailableData
from src.data_pipeline.feature_pipeline import load_dataset
from src.training_pipeline.models_factory import ModelsFactory
from src.training_pipeline.training_configs import TrainingConfig
from src.training_pipeline.training_pipeline import train, predict

mlflow.set_tracking_uri(uri="http://127.0.0.1:5050")

## load training config
training_config = TrainingConfig.from_yaml("configs/training_configs.yaml")

# load dataset
X, y = load_dataset(AvailableData.IRIS_DATASET)


## Apply train test split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    random_state=training_config.RANDOM_STATE,
    test_size=training_config.TEST_SIZE
)

params = {
    "solver": "lbfgs",
    "max_iter": 1000,
    "random_state": training_config.RANDOM_STATE,
}

model = ModelsFactory.init_model(
    model_name=training_config.MODEL_NAME,
    parameters=params
)

# Training process
model = train(model, X_train, y_train)
y_pred = predict(model, X_test)
cls_report = classification_report(y_true=y_test, y_pred=y_pred, output_dict=True)
print(cls_report)
mlflow.set_experiment("IRIS Classification V1")

with mlflow.start_run():

    # log model performance
    for label, metrics in cls_report.items():
        if isinstance(metrics, dict):
            for metric_name, value in metrics.items():
                mlflow.log_metric(f"{label}_{metric_name}", value)

    # log parameters
    mlflow.log_params(params)

    # infer signature

    signature = infer_signature(X_train, model.predict(X_train))


    # log model
    model_info = mlflow.sklearn.log_model(
        sk_model=model,
        name="LR",
        signature=signature,
        input_example=X_train,
        registered_model_name="LR V1"
    )


