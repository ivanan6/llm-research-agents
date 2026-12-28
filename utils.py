import json
import re
from typing import Dict, List, Tuple


def extract_json_from_text(text: str) -> dict:
    """Tries several strategies to recover a JSON object from LLM output."""

    text = text.strip()

    try:
        return json.loads(text)
    except Exception:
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
    except Exception:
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
    except Exception:
        pass

    raise ValueError(f"Could not extract valid JSON from text (length: {len(text)})")

def validate_agent_output(output: Dict, required_keys: List[str]) -> Tuple[bool, List[str]]:

    if output.get("parse_error"):
        return False, ["valid JSON"]

    missing_keys = []
    for key in required_keys:
        if key not in output:
            missing_keys.append(key)

    is_valid = len(missing_keys) == 0
    return is_valid, missing_keys


def format_conversation_history(history: List[Dict], max_turns: int = 3) -> str:

    if not history:
        return "No previous conversation."

    recent_history = history[-max_turns:] if len(history) > max_turns else history

    formatted = []
    for turn in recent_history:
        agent_name = turn.get("agent", "unknown")
        output = turn.get("output", {})

        output_str = json.dumps(output, indent=2)
        if len(output_str) > 500:
            output_str = output_str[:500] + "\n  ... (truncated)"

        formatted.append(f"[{agent_name}] → {output_str}")

    return "\n\n".join(formatted)


def build_error_response(error_msg: str, error_type: str = "ERROR") -> Dict:

    return {
        "ok": False,
        "status": error_type,
        "error": error_msg,
        "output": {},
        "next_agent": None
    }