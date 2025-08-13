from dataclasses import dataclass

import yaml
from typing import Union
from pathlib import Path

@dataclass
class TrainingConfig:

    RANDOM_STATE : int = 42
    TEST_SIZE: float = 0.15
    MODEL_NAME : str = 'LogisticRegression'


    @classmethod
    def from_yaml(cls, file_path: Union[str, Path]) -> 'TrainingConfig':

        with open(file_path, 'r') as f:
            config = yaml.safe_load(f)
        return cls(**config)
