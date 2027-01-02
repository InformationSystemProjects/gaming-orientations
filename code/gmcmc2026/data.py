"""Player and day panels for the prediction models."""
from dataclasses import dataclass

import pandas as pd


@dataclass
class DatasetBundle:
    panel: pd.DataFrame
    players: pd.DataFrame
    id_col: str
