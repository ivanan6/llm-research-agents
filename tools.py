from arxiv_tool import arxiv_search, ARXIV_TOOL_SCHEMA
from wiki_tool import wiki_summary, WIKI_TOOL_SCHEMA

TOOL_FUNCTIONS = {
    "arxiv_search": arxiv_search,
    "wiki_summary": wiki_summary
}

TOOL_SCHEMAS = [
    ARXIV_TOOL_SCHEMA,
    WIKI_TOOL_SCHEMA
]


def execute_tool(tool_name: str, arguments: dict) -> dict:

    if tool_name not in TOOL_FUNCTIONS:
        return {
            "ok": False,
            "status": "TOOL_NOT_FOUND",
            "error": f"Tool '{tool_name}' does not exist",
            "data": None
        }


    try:
        tool_function = TOOL_FUNCTIONS[tool_name]
        result = tool_function(**arguments)
        return result
    except TypeError as e:

        return {
            "ok": False,
            "status": "INVALID_ARGUMENTS",
            "error": f"Invalid arguments for {tool_name}: {str(e)}",
            "data": None
        }
    except Exception as e:

        return {
            "ok": False,
            "status": "EXECUTION_ERROR",
            "error": f"Error executing {tool_name}: {str(e)}",
            "data": None
        }


def format_tools_for_prompt(tool_names: list = None) -> str:

    import json

    if tool_names is None:
        schemas_to_use = TOOL_SCHEMAS
    else:
        schemas_to_use = [s for s in TOOL_SCHEMAS if s["name"] in tool_names]

    formatted = []
    for schema in schemas_to_use:
        formatted.append(f"""
Tool: {schema['name']}
Description: {schema['description']}
Parameters: {json.dumps(schema['parameters'], indent=2)}
""")

    return "\n".join(formatted)

def get_tool_schema(tool_name: str) -> dict:
    for schema in TOOL_SCHEMAS:
        if schema["name"] == tool_name:
            return schema
    return None