# utils.py
import json
import re
from typing import Dict, List, Tuple, Any


def extract_json_from_text(text: str) -> dict:
    import re

    text = text.strip()

    try:
        return json.loads(text)
    except:
        pass

    try:
        start = text.find('{')
        end = text.rfind('}') + 1
        if start != -1 and end > start:
            json_str = text[start:end]
            return json.loads(json_str)
    except Exception as e:
        pass

    try:
        cleaned = re.sub(r'```json\s*|\s*```', '', text)
        cleaned = cleaned.strip()
        return json.loads(cleaned)
    except:
        pass

    try:
        start = text.find('{')
        end = text.rfind('}') + 1
        if start != -1 and end > start:
            json_str = text[start:end]
            # Parse and re-dump to normalize
            parsed = json.loads(json_str)
            return parsed
    except Exception as e:
        pass

    try:
        cleaned = re.sub(r'//.*?\n|/\*.*?\*/', '', text, flags=re.DOTALL)
        start = cleaned.find('{')
        end = cleaned.rfind('}') + 1
        if start != -1 and end > start:
            json_str = cleaned[start:end]
            return json.loads(json_str)
    except:
        pass

    raise ValueError(f"Could not extract valid JSON from text (length: {len(text)})")

def validate_agent_output(output: Dict, required_keys: List[str]) -> Tuple[bool, List[str]]:
    """
    Proverava da li agent output ima sve potrebne ključeve.

    Args:
        output: Dictionary koji je agent vratio
        required_keys: Lista obaveznih ključeva (npr. ["output", "next_agent"])

    Returns:
        (is_valid, missing_keys) - True/False i lista ključeva koji nedostaju
    """

    # Ako je došlo do parse errora, nije validan
    if output.get("parse_error"):
        return False, ["valid JSON"]

    # Proveri svaki required key
    missing_keys = []
    for key in required_keys:
        if key not in output:
            missing_keys.append(key)

    is_valid = len(missing_keys) == 0
    return is_valid, missing_keys


def format_conversation_history(history: List[Dict], max_turns: int = 3) -> str:
    """
    Formatira conversation history za prompt.
    Uzima samo poslednje N turn-ova da ne troši previše tokena.

    Args:
        history: Lista dict-ova sa agent turns
        max_turns: Maksimalan broj turn-ova da uključi

    Returns:
        Formatiran string
    """
    if not history:
        return "No previous conversation."

    # Uzmi poslednje N turn-ova
    recent_history = history[-max_turns:] if len(history) > max_turns else history

    formatted = []
    for turn in recent_history:
        agent_name = turn.get("agent", "unknown")
        output = turn.get("output", {})

        # Skrati output ako je predug
        output_str = json.dumps(output, indent=2)
        if len(output_str) > 500:
            output_str = output_str[:500] + "\n  ... (truncated)"

        formatted.append(f"[{agent_name}] → {output_str}")

    return "\n\n".join(formatted)


def build_error_response(error_msg: str, error_type: str = "ERROR") -> Dict:
    """
    Kreira standardizovan error response dictionary.

    Args:
        error_msg: Poruka greške
        error_type: Tip greške

    Returns:
        Error dictionary
    """
    return {
        "ok": False,
        "status": error_type,
        "error": error_msg,
        "output": {},
        "next_agent": None  # Ili "synthesis" za recovery
    }