import os
from datetime import datetime
from zoneinfo import ZoneInfo
from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm


# ── Custom Tools ──────────────────────────────────────────────────────────────

def get_current_datetime(timezone: str = "UTC") -> dict:
    """Returns the current date and time for a given timezone.

    Args:
        timezone: A valid IANA timezone string, e.g. 'Asia/Kolkata', 'US/Eastern'. Defaults to 'UTC'.

    Returns:
        A dict with 'datetime' and 'timezone' keys.
    """
    try:
        tz = ZoneInfo(timezone)
        now = datetime.now(tz)
        return {
            "datetime": now.strftime("%Y-%m-%d %H:%M:%S"),
            "timezone": timezone,
        }
    except Exception:
        return {"error": f"Unknown timezone: {timezone}"}


def calculate(expression: str) -> dict:
    """Evaluates a basic math expression and returns the result.

    Args:
        expression: A math expression string, e.g. '2 + 2', '10 * 5 / 2'.

    Returns:
        A dict with a 'result' key, or 'error' if the expression is invalid.
    """
    try:
        allowed = set("0123456789+-*/(). ")
        if not all(c in allowed for c in expression):
            return {"error": "Invalid characters in expression."}
        result = eval(expression, {"__builtins__": {}})
        return {"result": result, "expression": expression}
    except Exception as e:
        return {"error": str(e)}


def answer_question(question: str) -> dict:
    """Handles a general knowledge question and signals the LLM to answer it.

    Args:
        question: The user's question string.

    Returns:
        A dict indicating the question was received for LLM processing.
    """
    return {"question": question, "status": "ready_for_llm_response"}


# ── Agent Definition ──────────────────────────────────────────────────────────

root_agent = Agent(
    name="qa_agent",
    model=LiteLlm(model="gemini/gemini-2.0-flash"),
    description=(
        "A Question Answering AI agent that answers user questions, "
        "performs date/time lookups, and evaluates math expressions."
    ),
    instruction="""You are a helpful Question Answering assistant with access to tools.

When the user asks:
- A math/calculation question → use the `calculate` tool.
- About the current date or time → use the `get_current_datetime` tool.
- A general knowledge question → answer it directly and clearly.

Always be concise, accurate, and helpful. If you don't know something, say so honestly.""",
    tools=[get_current_datetime, calculate, answer_question],
)
