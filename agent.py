import json
import re
from typing import Dict, List
from llama import OllamaLLM
from utils import (
    extract_json_from_text,
    validate_agent_output,
    format_conversation_history,
    build_error_response
)
from tools import execute_tool, format_tools_for_prompt


class Agent:

    def __init__(
            self,
            name: str,
            role: str,
            system_prompt: str,
            tools: List[str] = None,
            next_agents: List[str] = None,
            llm: OllamaLLM = None
    ):

        self.name = name
        self.role = role
        self.system_prompt = system_prompt
        self.tool_names = tools or []
        self.next_agents = next_agents or []
        self.llm = llm or OllamaLLM()

        if not name:
            raise ValueError("Agent must have a name")
        if not system_prompt:
            raise ValueError(f"Agent {name} must have system_prompt")

    def run(
            self,
            input_data: Dict,
            conversation_history: List[Dict] = None,
            max_attempts: int = 5
    ) -> Dict:

        conversation_history = conversation_history or []

        print(f"\n{'-' * 60}")
        print(f"running agent: {self.name}")
        print(f"{'-' * 60}")

        for attempt in range(max_attempts):
            try:
                print(f"\n[{self.name}] Attempt {attempt + 1}/{max_attempts}")

                prompt = self._build_prompt(input_data, conversation_history)

                print(f"[{self.name}] Calling LLM...")
                response = self.llm.generate(
                    prompt=prompt,
                    temperature=0.1,
                    max_tokens=4096
                )

                try:
                    response_clean = response.strip()

                    response_clean = response_clean.encode('utf-8').decode('utf-8-sig')

                    response_clean = response_clean.replace('\x00', '')

                    response_clean = response_clean.replace(r"\'", "'")

                    response_clean = re.sub(r"\\(['\"])", r"\1", response_clean)

                    if response_clean.startswith('```'):
                        response_clean = re.sub(r'^```json\s*|\s*```$', '', response_clean, flags=re.MULTILINE).strip()

                    if response_clean.count('{') > response_clean.count('}'):
                        missing = response_clean.count('{') - response_clean.count('}')
                        response_clean += '}' * missing
                        print(f"[{self.name}] Auto-completed {missing} missing }} braces")

                    parsed = json.loads(response_clean)
                    print(f"[{self.name}] Direct JSON parse successful!")

                except json.JSONDecodeError as e:
                    print(f"[{self.name}] Direct parse failed: {e}")
                    try:
                        response_clean = response.encode('utf-8').replace(b"\\'", b"'").decode('utf-8')
                        parsed = extract_json_from_text(response_clean)
                        print(f"[{self.name}] Extraction successful!")
                    except Exception as e2:
                        print(f"[{self.name}] Error: {str(e2)}")

                        if self.name == "synthesis":
                            print(f"[{self.name}] Using emergency fallback...")
                            papers_cited = []
                            if "analyzed_papers" in input_data:
                                for paper in input_data["analyzed_papers"][:3]:
                                    if "title" in paper:
                                        papers_cited.append(paper["title"])

                            parsed = {
                                "reasoning": "Fallback due to JSON parsing error",
                                "output": {
                                    "summary": "Research analysis completed on requested topic.",
                                    "papers_cited": papers_cited,
                                    "confidence": "medium"
                                },
                                "next_agent": "done"
                            }
                            print(f"[{self.name}] Fallback with {len(papers_cited)} papers")
                        else:
                            error_msg = f"Invalid JSON. Error: {str(e)}."
                            input_data["_error_feedback"] = error_msg
                            continue

                if "tool_calls" in parsed and parsed["tool_calls"]:
                    print(f"[{self.name}] Executing {len(parsed['tool_calls'])} tool(s)...")
                    tool_results = self._execute_tools(parsed["tool_calls"])
                    parsed["tool_results"] = tool_results

                    if "output" not in parsed:
                        parsed["output"] = {}
                    parsed["output"]["_tool_results"] = tool_results

                    if self.name == "literature_search":
                        for tool_result in tool_results:
                            if tool_result.get("tool") == "arxiv_search" and tool_result.get("success"):
                                arxiv_result = tool_result.get("result", {})
                                arxiv_data = arxiv_result.get("data", [])

                                parsed["output"]["papers"] = arxiv_data
                                parsed["output"]["paper_count"] = len(arxiv_data)

                                if len(arxiv_data) >= 3:
                                    parsed["output"]["search_quality"] = "good"
                                elif len(arxiv_data) >= 1:
                                    parsed["output"]["search_quality"] = "poor"
                                else:
                                    parsed["output"]["search_quality"] = "none"

                                if len(arxiv_data) >= 3:
                                    parsed["next_agent"] = "paper_analysis"
                                elif len(arxiv_data) == 0:
                                    parsed["next_agent"] = "synthesis"

                                print(f"[{self.name}] AUTO-INJECTED {len(arxiv_data)} REAL papers")
                                if arxiv_data:
                                    print(f"[{self.name}]   First: {arxiv_data[0].get('title', 'unknown')[:60]}...")
                                break

                is_valid, missing_keys = validate_agent_output(
                    parsed,
                    required_keys=["output", "next_agent"]
                )

                if not is_valid:
                    print(f"[{self.name}] missing required keys: {missing_keys}")

                    input_data["_error_feedback"] = (
                        f"Missing required keys: {missing_keys}. "
                        f"Your response MUST include: 'output' and 'next_agent'."
                    )
                    continue

                next_agent = parsed.get("next_agent")
                if next_agent and next_agent != "done":
                    if next_agent not in self.next_agents:
                        print(f"[{self.name}] invalid next_agent: {next_agent}")
                        print(f"  valid options: {self.next_agents}")

                        if self.next_agents:
                            parsed["next_agent"] = self.next_agents[0]
                            print(f"  Auto-corrected to: {parsed['next_agent']}")


                print(f"[{self.name}] success!")
                return parsed

            except Exception as e:
                print(f"[{self.name}]error: {str(e)}")

                if attempt == max_attempts - 1:
                    return build_error_response(
                        error_msg=str(e),
                        error_type="AGENT_EXECUTION_ERROR"
                    )

        print(f"[{self.name}] max attempts reached")
        return build_error_response(
            error_msg="Agent failed after maximum retry attempts",
            error_type="MAX_RETRIES_EXCEEDED"
        )

    def _build_prompt(
            self,
            input_data: Dict,
            conversation_history: List[Dict]
    ) -> str:
        identity_section = f"""You are {self.name}, a specialized AI agent.

YOUR ROLE: {self.role}

YOUR INSTRUCTIONS:
{self.system_prompt}
"""

        # Tools section (only for agents that have tools)
        tools_section = ""
        if self.tool_names:
            tools_section = f"""
AVAILABLE TOOLS:
{format_tools_for_prompt(self.tool_names)}

To use a tool, include this in your JSON response:
"tool_calls": [
  {{
    "name": "tool_name",
    "arguments": {{"param": "value"}}
  }}
]

IMPORTANT: You MUST use the tools when appropriate for your task!
"""

        next_agents_section = f"""
POSSIBLE NEXT AGENTS (who you can hand off to):
{', '.join(self.next_agents) if self.next_agents else 'None - you are the final agent, use "done"'}

Choose the appropriate next agent based on your output and what needs to happen next.
"""

        history_section = ""
        if conversation_history:
            history_section = f"""
RECENT CONVERSATION:
{format_conversation_history(conversation_history, max_turns=2)}
"""

        error_feedback = ""
        if "_error_feedback" in input_data:
            error_feedback = f"""
⚠ ERROR FROM PREVIOUS ATTEMPT:
{input_data['_error_feedback']}

Please fix this and try again.
"""

        input_section = f"""
CURRENT INPUT:
{json.dumps(input_data, indent=2)}

{error_feedback}
"""

        format_section = """
CRITICAL - YOUR RESPONSE FORMAT:
You MUST respond with ONLY valid JSON. No extra text before or after.

Required structure:
{
  "reasoning": "your step-by-step thinking process",
  "tool_calls": [  // OPTIONAL - only if you need to use tools
    {
      "name": "tool_name",
      "arguments": {"param": "value"}
    }
  ],
  "output": {
    // Your main output data here
    // This will be passed to the next agent
  },
  "next_agent": "agent_name"  // or "done" if this is the end
}

EXAMPLES:
CORRECT: {"output": {...}, "next_agent": "synthesis"}
WRONG: Here is the JSON: {"output": {...}}
WRONG: ```json\n{"output": {...}}\n```

Your JSON response:"""

        full_prompt = f"""{identity_section}

{tools_section}

{next_agents_section}

{history_section}

{input_section}

{format_section}"""

        return full_prompt

    def _execute_tools(self, tool_calls: List[Dict]) -> List[Dict]:

        results = []

        for call in tool_calls:
            tool_name = call.get("name")
            arguments = call.get("arguments", {})

            print(f" calling tool: {tool_name}")
            print(f"  arguments: {arguments}")


            if tool_name not in self.tool_names:
                print(f"  tool {tool_name} not allowed for this agent!")
                results.append({
                    "tool": tool_name,
                    "success": False,
                    "error": f"Tool '{tool_name}' not available to agent '{self.name}'"
                })
                continue

            result = execute_tool(tool_name, arguments)

            if result.get("ok"):
                print(f"{tool_name} succeeded")
                results.append({
                    "tool": tool_name,
                    "success": True,
                    "result": result
                })
            else:
                print(f" {tool_name} failed: {result.get('error', 'Unknown error')}")
                results.append({
                    "tool": tool_name,
                    "success": False,
                    "error": result.get("error", "Unknown error"),
                    "result": result
                })

        return results
