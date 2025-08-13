from sklearn import datasets
from sklearn.model_selection import train_test_split

from src.data_pipeline.data_models import AvailableData


def load_dataset(dataset_name: str):
    if dataset_name == AvailableData.IRIS_DATASET:
        return datasets.load_iris(return_X_y=True)

    raise ValueError(f"Pass a valid dataset name, Available datasets are : {AvailableData.all}")

