import json
from src.pipeline import train_and_evaluate

if __name__ == "__main__":
    results = train_and_evaluate()
    print("=== ClauseLens Training & Evaluation Complete ===")
    print(json.dumps({k: v for k, v in results.items() if not isinstance(v, dict)}, indent=2))
