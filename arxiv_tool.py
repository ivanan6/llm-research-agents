import requests
import xml.etree.ElementTree as ET
from typing import List, Dict, Optional

ARXIV_API = "http://export.arxiv.org/api/query"

ARXIV_TOOL_SCHEMA = {
    "name": "arxiv_search",
    "description": "Search Arxiv for scientific papers and return a list of entries with title/authors/published/summary/link.",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query (keywords)."},
            "max_results": {"type": "integer", "description": "Maximum number of papers to return.", "default": 5}
        },
        "required": ["query"]
    }
}


def arxiv_search(query: str, max_results: int = 5) -> Dict:
    """
    Vraća listu radova: title, id, authors, summary, published
    """
    try:
        params = {
            "search_query": f"all:{query}",
            "start": 0,
            "max_results": max_results,
        }
        r = requests.get(ARXIV_API, params=params, timeout=30)
        r.raise_for_status()

        root = ET.fromstring(r.text)
        ns = {"a": "http://www.w3.org/2005/Atom"}

        entries = []
        for entry in root.findall("a:entry", ns):
            title = (entry.find("a:title", ns).text or "").strip()
            arxiv_id = (entry.find("a:id", ns).text or "").strip()

            if "/" in arxiv_id:
                arxiv_id = arxiv_id.split("/")[-1]

            summary = (entry.find("a:summary", ns).text or "").strip()
            summary = summary[:500] + "..." if len(summary) > 500 else summary

            published = (entry.find("a:published", ns).text or "").strip()
            link_elem = entry.find("a:link[@title='pdf']", ns)
            pdf_url = link_elem.get("href") if link_elem is not None else ""
            authors = [a.find("a:name", ns).text.strip() for a in entry.findall("a:author", ns)]

            entries.append({
                "source": "arxiv",
                "id": arxiv_id,
                "title": title,
                "authors": authors,
                "published": published,
                "text": summary,
                "pdf_url": pdf_url,
            })

        if not entries:
            return {"ok": False, "status": "NO_RESULTS", "data": []}

        return {"ok": True, "status": "OK", "data": entries}

    except requests.exceptions.Timeout:
        return {"ok": False, "status": "TIMEOUT", "error": "Arxiv API timeout", "data": []}
    except requests.exceptions.RequestException as e:
        return {"ok": False, "status": "NETWORK_ERROR", "error": str(e), "data": []}
    except ET.ParseError:
        return {"ok": False, "status": "PARSE_ERROR", "error": "Failed to parse XML", "data": []}
    except Exception as e:
        return {"ok": False, "status": "ERROR", "error": str(e), "data": []}

