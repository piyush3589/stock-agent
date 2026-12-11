# Stock & Order Assistant (small tool-calling agent)

A customer asks "how many mild steel pipe 25mm in stock?", "price of hex bolt m10?" or "status of PO-1003?".
The model decides which tool to call; the tools read inventory and order CSVs; the reply is only sent if it
passes the guardrails. Otherwise a human takes over.

Unlike my `quote-pipeline` (fixed steps, no model), here the model chooses the next step - that is what makes it an agent.

## Flow
1. `agent.answer()` asks the model: call a tool or give a final answer
2. Tools (`stock_agent/tools.py`): `check_stock`, `get_price`, `order_status` - the only source of facts
3. Model reads the tool result and writes the reply
4. Guardrails check the reply, then it is returned. Every step is logged to `out/events.jsonl`

## Guardrails (each has a test)
- Only known tools, with the expected argument
- At most 4 model calls, then hand over
- Any crash (model, network, tool) -> `HANDOFF`, never a stack trace to the customer
- **Grounding:** every number in the reply must appear in a tool result or in the customer's question, else the reply is blocked
- Ambiguous item -> asks the customer to confirm; unknown item -> human

Statuses: `ANSWERED`, `CLARIFY`, `HANDOFF`.

## Run
    pip install -r requirements.txt
    python -m stock_agent.cli "how many mild steel pipe 25mm in stock?"
    python -m stock_agent.cli "status of PO-1003"
    python -m stock_agent.cli "stock of stel pipe 40mm"
    pytest -q

Default model is `MockLLM` (deterministic, offline). For a real model:

    $env:GROQ_API_KEY = "<your key>"        # PowerShell; never put the key in code
    python -m stock_agent.cli "stock of hex bolt m10" --llm groq

Expected tests: `21 passed, 4 skipped` (the 4 skipped are mine to write in `tests/test_your_tests.py`).

## Status / known limits
- **The Groq adapter has not been run against the real API yet** - only its parsing/error handling is tested with a faked HTTP response. Model name defaults to `llama-3.3-70b-versatile` (override with `GROQ_MODEL`).
- The mock model is keyword-based and handles one item per question.
- Grounding only checks numbers, not that they belong to the right item (see my TODO test).
- Sample data only (7 products, 3 orders). No WhatsApp/email integration, no auth.
