from dataclasses import dataclass


@dataclass
class AvailableData:

    IRIS_DATASET: str = 'Iris'


    @classmethod
    def all(cls):
        return cls.model_dump()

    @classmethod
    def model_dump(cls) -> dict:
        return {
            name: value
            for name, value in cls.__dict__.items()
            if not callable(value)  # exclude methods
               and not name.startswith("__")  # exclude metadata like __module__
               and name.isupper()
        }