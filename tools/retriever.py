import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Dict, List

import requests


class RetrievalError(Exception):
    pass


@dataclass
class RetrievedDoc:
    """标准化的检索结果结构。"""

    title: str
    url: str
    snippet: str

    def to_dict(self) -> Dict:
        return {"title": self.title, "url": self.url, "snippet": self.snippet}


class BaseRetriever:
    def retrieve(self, queries: List[str], k: int = 5) -> List[RetrievedDoc]:
        raise NotImplementedError


class TavilyRetriever(BaseRetriever):
    """Minimal Tavily REST retriever to avoid extra deps."""

    def __init__(self, api_key: str | None = None, k: int = 5, timeout: int = 20):
        self.api_key = api_key or os.getenv("TAVILY_API_KEY")
        self.k = k
        self.timeout = timeout
        if not self.api_key:
            raise RetrievalError("TAVILY_API_KEY is required for TavilyRetriever.")

    def _search_once(self, query: str, k: int) -> List[RetrievedDoc]:
        payload = {
            "query": query,
            "max_results": k,
            "include_raw_content": True,
        }
        resp = requests.post(
            "https://api.tavily.com/search",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=payload,
            timeout=self.timeout,
        )
        if resp.status_code != 200:
            raise RetrievalError(f"Tavily API error: {resp.status_code} {resp.text}")
        data = resp.json()
        return [
            RetrievedDoc(
                title=item.get("title", ""),
                url=item.get("url", ""),
                snippet=item.get("content", "") or item.get("snippet", ""),
            )
            for item in data.get("results", [])
        ]

    def retrieve(
        self,
        queries: List[str],
        k: int | None = None,
        max_threads: int = 3,
        retry: int = 2,
        backoff: float = 1.5,
    ) -> List[RetrievedDoc]:
        """
        并行检索 + 简单重试：
        - max_threads 控制并发
        - retry/backoff 控制失败重试
        """
        k = k or self.k
        results: List[RetrievedDoc] = []
        if not queries:
            return results

        def task(q: str):
            for attempt in range(retry + 1):
                try:
                    return q, self._search_once(q, k)
                except Exception:
                    if attempt >= retry:
                        return q, []
                    time.sleep(backoff * (attempt + 1))
            return q, []

        with ThreadPoolExecutor(max_workers=max_threads) as ex:
            futures = [ex.submit(task, q) for q in queries]
            for fut in as_completed(futures):
                _, docs = fut.result()
                results.extend(docs)
        return results


class HttpRetriever(BaseRetriever):
    """
    通用 HTTP 检索器，适配自建 OpenAI 兼容/任意 REST 接口。
    环境变量：
    - RETRIEVER_ENDPOINT: POST 地址
    - RETRIEVER_API_KEY: （可选）认证 key，将以 Bearer 形式放入 Authorization
    请求体约定：
    {
      "queries": [...],
      "k": <int>
    }
    返回格式约定：
    {
      "results": [
        {"title": "...", "url": "...", "snippet": "..."},
        ...
      ]
    }
    """

    def __init__(self, endpoint: str | None = None, api_key: str | None = None, timeout: int = 20):
        self.endpoint = endpoint or os.getenv("RETRIEVER_ENDPOINT")
        self.api_key = api_key or os.getenv("RETRIEVER_API_KEY")
        self.timeout = timeout
        if not self.endpoint:
            raise RetrievalError("缺少 RETRIEVER_ENDPOINT")

    def retrieve(
        self,
        queries: List[str],
        k: int | None = None,
        max_threads: int = 3,
        retry: int = 1,
        backoff: float = 1.5,
    ) -> List[RetrievedDoc]:
        k = k or 5
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        results: List[RetrievedDoc] = []
        if not queries:
            return results

        payload = {"queries": queries, "k": k}
        for attempt in range(retry + 1):
            try:
                resp = requests.post(
                    self.endpoint, headers=headers, json=payload, timeout=self.timeout
                )
                if resp.status_code != 200:
                    raise RetrievalError(f"Custom retriever error: {resp.status_code} {resp.text}")
                data = resp.json()
                for item in data.get("results", []):
                    results.append(
                        RetrievedDoc(
                            title=item.get("title", ""),
                            url=item.get("url", ""),
                            snippet=item.get("snippet", "") or item.get("content", ""),
                        )
                    )
                break
            except Exception:
                if attempt >= retry:
                    break
                time.sleep(backoff * (attempt + 1))
        return results
