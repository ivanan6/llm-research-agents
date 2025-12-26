import requests
from typing import Dict
from urllib.parse import quote

WIKI_API = "https://en.wikipedia.org/api/rest_v1/page/summary/"

WIKI_TOOL_SCHEMA = {
    "name": "wiki_summary",
    "description": "Fetch a short Wikipedia summary for a topic and return title/text/page url.",
    "parameters": {
        "type": "object",
        "properties": {
            "topic": {"type": "string", "description": "Wikipedia page title or topic."}
        },
        "required": ["topic"]
    }
}

def wiki_summary(topic: str) -> Dict:
    try:
        url = WIKI_API + quote(topic, safe='')
        r = requests.get(url, timeout=20, headers={"User-Agent": "agent-system/1.0"})
        if r.status_code == 404:
            return {"ok": False, "status": "NO_RESULTS", "data": None}
        r.raise_for_status()
        data = r.json()
        if data.get("type") == "disambiguation":
            return {
                "ok": False,
                "status": "DISAMBIGUATION",
                "error": f"Multiple pages found for '{topic}'. Please be more specific.",
                "data": None
            }

        extract = data.get("extract", "")
        title = data.get("title", topic)

        if not extract:
            return {"ok": False, "status": "NO_RESULTS", "data": None}

        # Truncate long extracts
        extract = extract[:600] + "..." if len(extract) > 600 else extract

        # Get page URL reliably
        page_url = data.get("content_urls", {}).get("desktop", {}).get("page", "")
        if not page_url:
            # Fallback: construct from title
            page_url = f"https://en.wikipedia.org/wiki/{quote(title, safe='')}"

        return {
            "ok": True,
            "status": "OK",
            "data": {
                "source": "wikipedia",
                "id": page_url,
                "title": title,
                "text": extract
            }
        }

    except Exception as e:
        return {"ok": False, "status": "ERROR", "error": str(e), "data": None}