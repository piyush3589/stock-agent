"""The 'brain'. Two interchangeable implementations with one method:
    decide(history) -> {"tool": name, "args": {...}}  or  {"final": "text"}
MockLLM is deterministic (tests + offline demo). GroqLLM talks to a real model;
its key comes from the GROQ_API_KEY environment variable and is never stored in code."""
import json
import os
import re

STOP = set("""how many much what is the a an of in on for do you have there available availability stock
price rate cost please tell me about kitna kitni hai hain ka ki ke kya mujhe batao bata abhi""".split())


class MockLLM:
    def decide(self, history):
        question = history[0]["content"]
        tool_results = [m for m in history if m["role"] == "tool"]
        if tool_results:
            return {"final": self._compose(tool_results[-1])}

        m = re.search(r"PO-\d+", question, re.IGNORECASE)
        if m:
            return {"tool": "order_status", "args": {"order_id": m.group(0).upper()}}

        if not re.search(r"stock|available|availability|have|many|kitna|kitni|price|rate|cost|kimat|bhav", question, re.IGNORECASE):
            return {"final": "Which item or order number do you mean?"}

        words = [w for w in re.sub(r"[^a-z0-9\. ]+", " ", question.lower()).split() if w not in STOP]
        item = " ".join(words)
        if not item:
            return {"final": "Which item or order number do you mean?"}
        if re.search(r"price|rate|cost|kimat|bhav", question, re.IGNORECASE):
            return {"tool": "get_price", "args": {"item_name": item}}
        return {"tool": "check_stock", "args": {"item_name": item}}

    @staticmethod
    def _compose(tool_msg):
        r, name = tool_msg["content"], tool_msg["name"]
        if r["status"] == "ambiguous":
            return "Did you mean: " + " / ".join(r["options"]) + "?"
        if r["status"] == "not_found":
            return "I could not find that. A team member will check and reply."
        if name == "check_stock":
            return f"{r['name']}: {r['stock']} {r['unit']} in stock."
        if name == "get_price":
            return f"{r['name']}: Rs {r['price']:g} per {r['unit']}."
        return f"Order {r['order_id']} is {r['order_status']}, ETA {r['eta']}."


SYSTEM_PROMPT = """You are a stock and order assistant for a small manufacturer.
Use ONLY tool results for any number, price, stock level, status or date. Never guess.
If a tool says not_found or ambiguous, say so; do not make something up.
Tools: check_stock(item_name), get_price(item_name), order_status(order_id).
Reply with ONLY JSON: {"tool": "<name>", "args": {...}} to call a tool, or {"final": "<reply to customer>"}."""


class GroqLLM:
    URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self, model=None, post=None):
        self.model = model or os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
        if post is None:
            import requests
            post = requests.post
        self._post = post

    def _messages(self, history):
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
        for m in history:
            if m["role"] == "user":
                msgs.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                msgs.append({"role": "assistant", "content": json.dumps(m["decision"])})
            else:
                msgs.append({"role": "user", "content": f"TOOL RESULT {m['name']}: {json.dumps(m['content'])}"})
        return msgs

    def decide(self, history):
        key = os.environ.get("GROQ_API_KEY")
        if not key:
            raise RuntimeError("GROQ_API_KEY is not set")
        resp = self._post(
            self.URL,
            headers={"Authorization": f"Bearer {key}"},
            json={"model": self.model, "messages": self._messages(history),
                  "temperature": 0, "response_format": {"type": "json_object"}},
            timeout=30,
        )
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"]["content"]
        decision = json.loads(text)
        if not isinstance(decision, dict) or not ({"tool", "final"} & decision.keys()):
            raise ValueError(f"model returned unusable JSON: {text[:120]}")
        return decision
