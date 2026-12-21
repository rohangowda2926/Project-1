"""Run the held-out churn evaluation on IBM's public sample CSV."""

import json
from pathlib import Path
import tempfile
from urllib.request import urlopen

from ml.train import train_models

SOURCE = ("https://raw.githubusercontent.com/IBM/"
          "telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv")
MAX_BYTES = 2_000_000


def main():
    with urlopen(SOURCE, timeout=30) as response:
        payload = response.read(MAX_BYTES + 1)
    if not payload or len(payload) > MAX_BYTES:
        raise ValueError("Unexpected public dataset size")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "Telco-Customer-Churn.csv"
        path.write_bytes(payload)
        metrics = train_models(path)
    print(json.dumps({"source": SOURCE, "metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
