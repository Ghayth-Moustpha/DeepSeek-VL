import requests
from typing import List, Tuple, Dict


def query_remote(host: str, text: str, top_k: int = 1) -> List[Tuple[str, Dict[str, str]]]:
    url = host.rstrip("/") + "/query"
    payload = {"text": text, "top_k": top_k}
    resp = requests.post(url, json=payload, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    results = []
    for item in data:
        results.append((item.get("id"), {"action": item.get("action"), "justification": item.get("justification" )}))
    return results
