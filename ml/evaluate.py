"""Display metrics from the untouched held-out split used during training.

The prior script evaluated on all rows, including training rows, and therefore
could not be used to report test performance.
"""

import json
from pathlib import Path

METRICS = Path(__file__).resolve().parents[1] / "metrics.json"


def evaluate_model():
    if not METRICS.is_file():
        raise FileNotFoundError("Run python -m ml.train first to create metrics.json")
    result = json.loads(METRICS.read_text(encoding="utf-8"))
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    evaluate_model()
