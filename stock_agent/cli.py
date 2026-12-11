import argparse
import json
from pathlib import Path
from .agent import answer
from .llm import MockLLM, GroqLLM
from .tools import load_csv

ROOT = Path(__file__).resolve().parent.parent


def main():
    p = argparse.ArgumentParser(description="Answer a stock / price / order-status question")
    p.add_argument("question")
    p.add_argument("--llm", choices=["mock", "groq"], default="mock")
    a = p.parse_args()
    data = {"inventory": load_csv(ROOT / "data" / "inventory.csv"),
            "orders": load_csv(ROOT / "data" / "orders.csv")}
    (ROOT / "out").mkdir(exist_ok=True)
    llm = MockLLM() if a.llm == "mock" else GroqLLM()
    print(json.dumps(answer(a.question, llm, data, ROOT / "out" / "events.jsonl"), indent=2))


if __name__ == "__main__":
    main()
