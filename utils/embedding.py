import math
import os
import re
from collections import Counter
from typing import Dict, List

import numpy as np
from openai import OpenAI


class SimpleEmbedder:
    """
    简单可复现的嵌入器：
    - 基于 token 计数 + 哈希映射到固定维度
    - 避免外部服务依赖，确保示例可运行
    - 仅用于演示相似度合并，并非高质量语义向量
    """

    def __init__(self, dim: int = 256):
        self.dim = dim

    def encode(self, text: str) -> List[float]:
        """将文本编码为定长向量（L2 归一化）。"""
        tokens = _tokenize(text)
        counts = Counter(tokens)
        vec = np.zeros(self.dim, dtype=float)
        for tok, c in counts.items():
            idx = hash(tok) % self.dim
            vec[idx] += c
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.tolist()


def cosine_similarity(a: List[float], b: List[float]) -> float:
    """计算余弦相似度，处理零向量回退为 0。"""
    if not a or not b:
        return 0.0
    va = np.array(a, dtype=float)
    vb = np.array(b, dtype=float)
    denom = (np.linalg.norm(va) * np.linalg.norm(vb))
    if denom == 0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def _tokenize(text: str) -> List[str]:
    text = text.lower()
    return [t for t in re.split(r"[^a-z0-9\u4e00-\u9fa5]+", text) if t]


class RemoteEmbedder:
    """
    使用 OpenAI 兼容接口（可自建 vLLM）计算 embedding。
    需设置：
    - EMBEDDER_API_KEY（或沿用 OPENAI_API_KEY）
    - EMBEDDER_BASE_URL（若使用自建接口）
    - EMBEDDER_MODEL（未设置时默认 text-embedding-3-small）
    """

    def __init__(self):
        api_key = (
            os.getenv("EMBEDDER_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or os.getenv("CUSTOM_OPENAI_API_KEY")
        )
        base_url = os.getenv("EMBEDDER_BASE_URL") or os.getenv("OPENAI_BASE_URL")
        self.model = os.getenv("EMBEDDER_MODEL", "text-embedding-3-small")
        if not api_key:
            raise ValueError("缺少 EMBEDDER_API_KEY/OPENAI_API_KEY")
        self.client = OpenAI(api_key=api_key, base_url=base_url)

    def encode(self, text: str) -> List[float]:
        resp = self.client.embeddings.create(model=self.model, input=[text])
        return resp.data[0].embedding
