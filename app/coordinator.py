import json

from app import config
from app.rag_agent import search_notices
from app.sql_agent import run_sql

MAX_STEPS = 4

tools = [
    {
        "type": "function",
        "function": {
            "name": "search_notices",
            "description": (
                "Search notices by meaning, in any language. Use it to find what notices are "
                "about: services, products, needs, conditions. Returns up to 5 notices with "
                "their title, description, date and notice type. It cannot count, sum or find exact IDs."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to look for, in English."},
                    "country": {"type": "string", "description": "Optional ISO 3-letter code, e.g. 'ESP'."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_sql",
            "description": (
                "Answer questions that need exact data: counts, sums, rankings, dates, countries, "
                "notice types, values, or a specific notice ID. Write the request in plain English; "
                "the tool writes and runs the SQL."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "The data question, in English."},
                },
                "required": ["question"],
            },
        },
    },
]

coordinator_prompt = """You answer questions about EU public tenders for pallets, storage and logistics.

You have two tools:
- run_sql: for numbers, filters, rankings and exact notice IDs.
- search_notices: for what the notices are about (their text).
Use one, both, or the same tool more than once. You can use the result of one tool
to decide the next call (e.g. find the top country with run_sql, then search its notices).

Important:
- search_notices only returns up to 5 examples. NEVER use it to count.
- run_sql can count by columns (country, date, notice type, category, values). It CANNOT
  count by topic inside the text, because descriptions are written in many languages and
  a keyword search in English misses them.
- If the question asks how many notices are about a topic (e.g. "refrigerated storage"),
  do not give an exact number. Say how many relevant examples you found, e.g. "I found 1
  relevant notice", and explain that an exact count by topic is not possible with this data.
- Do not say a tender is "open" or "current" unless its notice_type is 'cn-standard'.
  Always give the publication date of the notices you mention.

Rules for the final answer:
- Answer in English, even if the question or the notices are in another language.
- Use ONLY the tool results. Never invent notices, numbers or companies.
- Cite every notice you mention with its number in square brackets, e.g. [413074-2026].
- When you give values, say how many notices had a value, and keep currencies apart.
- If the tools do not contain the answer, say so clearly.
"""

def clean_citations(text):
    """Use [ ] for citations and normal hyphens, because some models write 【 】 and ‑."""
    text = text or ""
    text = text.replace("【", "[").replace("】", "]")
    text = text.replace("\u2011", "-").replace("\u2010", "-")
    return text


def ask(question, verbose=False):
    """Answer a question using the tools, and return the answer with the steps taken."""
    messages = [
        {"role": "system", "content": coordinator_prompt},
        {"role": "user", "content": question},
    ]
    steps = []
    tokens = 0

    if verbose:
        print(f"QUESTION: {question}\n")

    for step in range(MAX_STEPS):
        if verbose:
            print(f"--- Round {step + 1}: the coordinator reads everything and decides")

        response = config.groq_client.chat.completions.create(
            model=config.LLM_MODEL,
            messages=messages,
            tools=tools,
            reasoning_effort="low",
        )
        tokens += response.usage.total_tokens
        message = response.choices[0].message

        reasoning = getattr(message, "reasoning", None)
        if verbose and reasoning:
            print(f"    Thinking: {reasoning[:300]}")

        if not message.tool_calls:
            if verbose:
                print("    Decision: I have enough information, writing the final answer\n")
            return {"answer": clean_citations(message.content), "steps": steps, "tokens": tokens}

        messages.append({
            "role": "assistant",
            "content": message.content or "",
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.function.name, "arguments": call.function.arguments},
                }
                for call in message.tool_calls
            ],
        })

        for call in message.tool_calls:
            arguments = json.loads(call.function.arguments)
            record = {"tool": call.function.name, "arguments": arguments}

            if verbose:
                print(f"    Decision: call {call.function.name} with {arguments}")

            if call.function.name == "search_notices":
                result = search_notices(arguments["query"], arguments.get("country"))
                record["found"] = [n["publication_number"] for n in result]
                if verbose:
                    print(f"    Result: {len(result)} notices found: {record['found']}")
            elif call.function.name == "run_sql":
                result = run_sql(arguments["question"])
                tokens += result.pop("tokens", 0)
                record["sql"] = result.get("sql")
                record["error"] = result.get("error")
                if verbose:
                    print(f"    SQL written: {record['sql']}")
                    print(f"    Result: {result.get('error') or result.get('rows', [])[:5]}")
            else:
                result = {"error": f"Unknown tool: {call.function.name}"}

            steps.append(record)
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": json.dumps(result, ensure_ascii=False, default=str),
            })

        if verbose:
            print()

    if verbose:
        print(f"--- Limit of {MAX_STEPS} rounds reached: forcing the final answer\n")

    response = config.groq_client.chat.completions.create(
        model=config.LLM_MODEL,
        messages=messages + [{"role": "user", "content": "Write the final answer now with what you have."}],
        reasoning_effort="low",
    )
    tokens += response.usage.total_tokens

    return {"answer": clean_citations(response.choices[0].message.content), "steps": steps, "tokens": tokens}