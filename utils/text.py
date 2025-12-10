import re
from typing import List


def clean_queries(raw: str, max_queries: int = 3) -> List[str]:
    """将 LLM 输出拆分为若干条检索 query，并清洗前缀/引号。"""
    parts = [p.strip(" -\n\t") for p in raw.split("\n") if p.strip()]
    cleaned = [re.sub(r'^[0-9]+[.)]\s*', "", p).strip('" ').strip() for p in parts]
    return [q for q in cleaned if q][:max_queries]


def normalize_citations(text: str) -> str:
    """规范引用格式：将 [1, 2] 变为 [1][2]。"""
    def repl(match: re.Match):
        inside = match.group(1)
        items = re.split(r"[,\s]+", inside)
        items = [i for i in items if i]
        return "".join(f"[{i}]" for i in items)

    return re.sub(r"\[(.*?)\]", repl, text)


def strip_after_hint(text: str, hint: str) -> str:
    """如果出现提示词，截断其后的内容。"""
    if hint in text:
        return text.split(hint)[0].strip()
    return text.strip()


def truncate_sentences(text: str, max_sentences: int = 6) -> str:
    """按句号/问号分割，保留前 max_sentences 句，避免过长输出。"""
    sentences = re.split(r"(?<=[。.!?])\s+", text.strip())
    return " ".join(sentences[:max_sentences])
