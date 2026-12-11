"""The loop: ask the model what to do, run the tool it picks, repeat until it gives a final answer.

Guardrails (each one has a test):
  1. Model may only call tools in TOOLS, with the expected argument.
  2. At most MAX_STEPS model calls; otherwise hand over to a human.
  3. Any crash (model, network, tool) -> HANDOFF, never an exception to the customer.
  4. Grounding: every number in the final reply must appear in a tool result or in the
     customer's own question. Otherwise the reply is NOT sent; a human takes over.
  5. Every step is appended to a JSONL log.
"""
import json
import re
import time
from .tools import TOOLS

MAX_STEPS = 4
ANSWERED, CLARIFY, HANDOFF = "ANSWERED", "CLARIFY", "HANDOFF"
HANDOFF_REPLY = "Thanks, I am passing this to a team member who will reply shortly."


def numbers_in(text: str) -> set:
    out = set()
    for t in re.findall(r"\d[\d,]*\.?\d*", text):
        t = t.replace(",", "").rstrip(".")
        if "." in t:
            t = t.rstrip("0").rstrip(".")   # 3150.0 and 3150 are the same number
        out.add(t)
    return out


def is_grounded(reply: str, question: str, tool_results: list) -> bool:
    allowed = numbers_in(question)
    for r in tool_results:
        allowed |= numbers_in(json.dumps(r["content"]))
    return numbers_in(reply) <= allowed


def _log(path, event):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), **event}, ensure_ascii=False) + "\n")


def _handoff(reason, steps, log_path, question):
    res = {"status": HANDOFF, "reply": HANDOFF_REPLY, "reason": reason, "steps": steps}
    _log(log_path, {"question": question, **res})
    return res


def answer(question: str, llm, data: dict, log_path) -> dict:
    history = [{"role": "user", "content": question}]
    steps = 0
    try:
        while steps < MAX_STEPS:
            steps += 1
            decision = llm.decide(history)
            _log(log_path, {"question": question, "step": steps, "decision": decision})

            if "final" in decision:
                tool_results = [m for m in history if m["role"] == "tool"]
                reply = str(decision["final"])
                if not is_grounded(reply, question, tool_results):
                    return _handoff("ungrounded_numbers", steps, log_path, question)
                if not tool_results:
                    status = CLARIFY
                else:
                    last = tool_results[-1]["content"]["status"]
                    status = {"found": ANSWERED, "ambiguous": CLARIFY}.get(last, HANDOFF)
                res = {"status": status, "reply": reply, "steps": steps}
                _log(log_path, {"question": question, **res})
                return res

            name = decision.get("tool")
            if name not in TOOLS:
                return _handoff(f"unknown_tool:{name}", steps, log_path, question)
            fn, arg_name = TOOLS[name]
            args = decision.get("args") or {}
            if arg_name not in args or not str(args[arg_name]).strip():
                return _handoff(f"bad_args:{name}", steps, log_path, question)

            result = fn(**{arg_name: str(args[arg_name])}, **data)
            _log(log_path, {"question": question, "step": steps, "tool": name, "result": result})
            history.append({"role": "assistant", "decision": decision})
            history.append({"role": "tool", "name": name, "content": result})

        return _handoff("max_steps", steps, log_path, question)
    except Exception as e:  # boundary catch: the customer never sees a stack trace
        return _handoff(f"error:{type(e).__name__}:{e}", steps, log_path, question)
