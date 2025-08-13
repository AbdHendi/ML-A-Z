from typing import Union
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

def train(
        model: BaseEstimator,
        X_train: Union[np.ndarray, pd.DataFrame],
        y_train: Union[np.ndarray, pd.DataFrame]
):
    model.fit(X_train, y_train)
    return model


def predict(model: BaseEstimator, X_test: Union[np.ndarray, pd.DataFrame]):
    return model.predict(X_test)


