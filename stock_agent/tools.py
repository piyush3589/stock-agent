"""Tools the agent may call. They are the ONLY source of facts (stock, price, order status).
Every tool returns a dict with a `status`: found | ambiguous | not_found."""
import csv
import difflib
import re
from pathlib import Path

AUTO_THRESHOLD = 0.90
REVIEW_THRESHOLD = 0.60


def normalize(name: str) -> str:
    name = re.sub(r"[^a-z0-9\. ]+", " ", name.lower())
    return re.sub(r"\s+", " ", name).strip()


def _score(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, normalize(a), normalize(b)).ratio()


def load_csv(path) -> list[dict]:
    with open(Path(path), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def find_item(name: str, inventory: list[dict]) -> dict:
    scored = sorted(((_score(name, r["name"]), r) for r in inventory), key=lambda t: -t[0])
    best_score, best = scored[0]
    if best_score >= AUTO_THRESHOLD:
        return {"status": "found", "item": best, "score": round(best_score, 2)}
    if best_score >= REVIEW_THRESHOLD:
        return {"status": "ambiguous", "options": [r["name"] for s, r in scored[:3]]}
    return {"status": "not_found"}


def check_stock(item_name: str, inventory: list[dict], **_) -> dict:
    r = find_item(item_name, inventory)
    if r["status"] != "found":
        return r
    it = r["item"]
    return {"status": "found", "name": it["name"], "stock": int(it["stock"]), "unit": it["unit"]}


def get_price(item_name: str, inventory: list[dict], **_) -> dict:
    r = find_item(item_name, inventory)
    if r["status"] != "found":
        return r
    it = r["item"]
    return {"status": "found", "name": it["name"], "price": float(it["price"]), "unit": it["unit"]}


def order_status(order_id: str, orders: list[dict], **_) -> dict:
    for o in orders:
        if o["order_id"].upper() == order_id.upper():
            return {"status": "found", "order_id": o["order_id"], "order_status": o["status"], "eta": o["eta"]}
    return {"status": "not_found"}


# name -> (function, argument name the model must supply)
TOOLS = {
    "check_stock": (check_stock, "item_name"),
    "get_price": (get_price, "item_name"),
    "order_status": (order_status, "order_id"),
}
