from pydantic import BaseModel
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


class AvailableModels:
    LOGISTIC_REGRESSION: str = 'LogisticRegression'
    SVM: str = 'SVM'
    DECISION_TREE : str = 'DecisionTree'


    @classmethod
    def has_field(cls, name: str) -> bool:
        return name.lower() in (f.lower() for f in cls.model_dump().keys())

    @classmethod
    def has_value(cls, value: str) -> bool:
        return value.lower() in (str(v).lower() for v in cls.model_dump().values())

    @classmethod
    def model_dump(cls) -> dict:
        return {
            name: value
            for name, value in cls.__dict__.items()
            if not callable(value)  # exclude methods
               and not name.startswith("__")  # exclude metadata like __module__
               and name.isupper()
        }



class ModelsFactory:
    models = {
        AvailableModels.LOGISTIC_REGRESSION: LogisticRegression,
        AvailableModels.SVM: SVC,
        AvailableModels.DECISION_TREE: DecisionTreeClassifier,
    }

    @classmethod
    def init_model(cls, model_name:str, parameters:dict):


        if not AvailableModels.has_value(model_name):
            raise ValueError(f"Unsupported Model {model_name}, Use one of these models : {AvailableModels.model_dump().values()}")

        return cls.models[model_name](**parameters)


