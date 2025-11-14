import pandas as pd
from pathlib import Path

base = Path(__file__).resolve().parent / "dw"

kpi = pd.read_parquet(base / "kpi_mensal.parquet")
print(kpi)
