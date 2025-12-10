from datetime import datetime
from typing import Iterable


def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S")


def log_info(msg: str) -> None:
    """Lightweight console logger with timestamp."""
    print(f"[{_ts()}][INFO] {msg}")


def messages_to_str(messages: Iterable) -> str:
    """Render LangChain messages into a readable string for logging."""
    lines = []
    for msg in messages:
        role = getattr(msg, "type", None) or getattr(msg, "role", None) or msg.__class__.__name__
        content = getattr(msg, "content", None) or str(msg)
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def log_llm_call(messages: Iterable, response_text: str) -> None:
    """Print prompt and response for debugging."""
    try:
        prompt_text = messages_to_str(messages)
    except Exception:
        prompt_text = str(messages)
    print("\n=== LLM PROMPT ===\n" + prompt_text + "\n")
    print("=== LLM RESPONSE ===\n" + (response_text or "") + "\n")
