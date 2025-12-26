# agent.py
import json
import re
from typing import Dict, List, Optional
from llama import OllamaLLM
from utils import (
    extract_json_from_text,
    validate_agent_output,
    format_conversation_history,
    build_error_response
)
from tools import execute_tool, format_tools_for_prompt


class Agent:
    """
    Osnovna klasa za LLM agente.

    Svaki agent ima:
    - ime (unique identifier)
    - ulogu (šta radi)
    - system prompt (instrukcije)
    - alate koje može koristiti
    - listu mogućih sledećih agenata
    """

    def __init__(
            self,
            name: str,
            role: str,
            system_prompt: str,
            tools: List[str] = None,
            next_agents: List[str] = None,
            llm: OllamaLLM = None
    ):
        """
        Inicijalizuje agenta.

        Args:
            name: Jedinstveno ime agenta (npr. "query_analyzer")
            role: Kratak opis uloge (npr. "analyzing user queries")
            system_prompt: Detaljne instrukcije šta agent treba da radi
            tools: Lista IMENA alata koje agent može koristiti (npr. ["arxiv_search"])
            next_agents: Lista imena agenata na koje može da prebaci posao
            llm: LLM instanca (deljeno između svih agenata)
        """
        self.name = name
        self.role = role
        self.system_prompt = system_prompt
        self.tool_names = tools or []  # Lista IMENA alata
        self.next_agents = next_agents or []
        self.llm = llm or OllamaLLM()  # Ako nije prosleđen, napravi novi

        # Validacija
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
        """
        Glavna metoda - izvršava agenta sa retry logikom.

        Args:
            input_data: Input dictionary za ovog agenta
            conversation_history: Prethodna konverzacija (lista dict-ova)
            max_attempts: Broj pokušaja ako parsing/validacija ne uspe

        Returns:
            Agent output dictionary sa keys: output, next_agent
        """

        conversation_history = conversation_history or []

        print(f"\n{'-' * 60}")
        print(f"running agent: {self.name}")
        print(f"{'-' * 60}")

        # Pokušaj do max_attempts puta
        for attempt in range(max_attempts):
            try:
                print(f"\n[{self.name}] Attempt {attempt + 1}/{max_attempts}")

                # 1. Build prompt
                prompt = self._build_prompt(input_data, conversation_history)
                # if self.name == "synthesis":
                #     max_tokens = 2048  # Više za synthesis
                #     temperature = 0.2  # Malo više za kreativnost
                # else:
                #     max_tokens = 1024
                #     temperature = 0.1
                # Debug: prikaži prompt (opciono, zakomentiraj u produkciji)
                # print(f"\n--- PROMPT ---\n{prompt}\n--- END PROMPT ---\n")

                # 2. Call LLM
                print(f"[{self.name}] Calling LLM...")
                response = self.llm.generate(
                    prompt=prompt,
                    temperature=0.1,
                    max_tokens=4096
                )

                # # === DEBUGGING ===
                # if self.name == "synthesis":
                #     print("\n" + "=" * 70)
                #     print("SYNTHESIS DEBUG - FULL LLM RESPONSE:")
                #     print("=" * 70)
                #     print(response)
                #     print("=" * 70)
                #     print(f"Length: {len(response)} chars")
                #     print(f"Starts with: {response[:50]}")
                #     print(f"Ends with: {response[-50:]}")
                #     print("=" * 70 + "\n")
                # # === END DEBUG ===

                # print(f"[{self.name}] LLM response length: {len(response)} chars")

                # # === DEBUG BYTES ===
                # if self.name == "synthesis":
                #     print(f"\n[DEBUG] Response bytes (first 200):")
                #     print(response[:200].encode('utf-8'))
                #     print(f"\n[DEBUG] Response bytes (last 200):")
                #     print(response[-200:].encode('utf-8'))
                #
                #     # Check for weird characters
                #     for i, char in enumerate(response):
                #         if ord(char) > 127 or ord(char) < 32 and char not in ['\n', '\r', '\t', ' ']:
                #             print(f"[DEBUG] Weird char at position {i}: {repr(char)} (ord={ord(char)})")
                # # === END DEBUG ===

                # Parse response (attempt to extract JSON)
                try:
                    # === CLEAN RESPONSE FIRST ===
                    response_clean = response.strip()

                    # Remove BOM
                    response_clean = response_clean.encode('utf-8').decode('utf-8-sig')

                    # Remove null bytes
                    response_clean = response_clean.replace('\x00', '')

                    # === FIX ALL ESCAPE ISSUES ===
                    # Replace \' with ' (Python will interpret string escapes)
                    response_clean = response_clean.replace(r"\'", "'")

                    # Or more aggressively - remove backslash before quotes/apostrophes
                    import re
                    response_clean = re.sub(r"\\(['\"])", r"\1", response_clean)

                    # Remove markdown code fences
                    if response_clean.startswith('```'):
                        response_clean = re.sub(r'^```json\s*|\s*```$', '', response_clean, flags=re.MULTILINE).strip()

                    # === AUTO-COMPLETE INCOMPLETE JSON ===
                    if response_clean.count('{') > response_clean.count('}'):
                        # Nedostaju zatvarajuće zagrade
                        missing = response_clean.count('{') - response_clean.count('}')
                        response_clean += '}' * missing
                        print(f"[{self.name}] Auto-completed {missing} missing }} braces")
                    # === TRY DIRECT PARSE ===
                    parsed = json.loads(response_clean)
                    print(f"[{self.name}] Direct JSON parse successful!")

                except json.JSONDecodeError as e:
                    print(f"[{self.name}] Direct parse failed: {e}")
                    try:
                        # Clean and try extraction
                        response_clean = response.encode('utf-8').replace(b"\\'", b"'").decode('utf-8')
                        parsed = extract_json_from_text(response_clean)
                        print(f"[{self.name}] Extraction successful!")
                    except Exception as e2:
                        print(f"[{self.name}] Error: {str(e2)}")

                        # === FALLBACK FOR SYNTHESIS ===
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

                # # 3. Parse JSON response
                # parsed = extract_json_from_text(response)
                #
                # # Proveri da li je parsing uspeo
                # if parsed.get("parse_error"):
                #     print(f"[{self.name}] ⚠ JSON parsing failed, retrying...")
                #     print(f"  Raw response: {parsed.get('raw_response', '')[:200]}...")
                #
                #     # Dodaj feedback za sledeći pokušaj
                #     input_data["_error_feedback"] = (
                #         "Previous response was not valid JSON. "
                #         "Respond with ONLY valid JSON, no extra text."
                #     )
                #     continue

                # 4. Execute tool calls if any
                if "tool_calls" in parsed and parsed["tool_calls"]:
                    print(f"[{self.name}] Executing {len(parsed['tool_calls'])} tool(s)...")
                    tool_results = self._execute_tools(parsed["tool_calls"])
                    parsed["tool_results"] = tool_results

                    # Dodaj tool results u output (agent može da ih koristi)
                    if "output" not in parsed:
                        parsed["output"] = {}
                    parsed["output"]["_tool_results"] = tool_results

                    # ========== AUTO-INJECTION: FORCE REAL DATA ==========
                    # Literature Search: Override sa pravim papers iz Arxiv
                    if self.name == "literature_search":
                        for tool_result in tool_results:
                            if tool_result.get("tool") == "arxiv_search" and tool_result.get("success"):
                                arxiv_result = tool_result.get("result", {})
                                arxiv_data = arxiv_result.get("data", [])

                                # FORCE: Zameni bilo šta što je LLM napisao
                                parsed["output"]["papers"] = arxiv_data
                                parsed["output"]["paper_count"] = len(arxiv_data)

                                # Auto-set search_quality
                                if len(arxiv_data) >= 3:
                                    parsed["output"]["search_quality"] = "good"
                                elif len(arxiv_data) >= 1:
                                    parsed["output"]["search_quality"] = "poor"
                                else:
                                    parsed["output"]["search_quality"] = "none"

                                # Auto-set next_agent
                                if len(arxiv_data) >= 3:
                                    parsed["next_agent"] = "paper_analysis"
                                elif len(arxiv_data) == 0:
                                    parsed["next_agent"] = "synthesis"

                                print(f"[{self.name}] AUTO-INJECTED {len(arxiv_data)} REAL papers")
                                if arxiv_data:
                                    print(f"[{self.name}]   First: {arxiv_data[0].get('title', 'unknown')[:60]}...")
                                break
                    # ========== END AUTO-INJECTION ==========

                # 5. Validate output structure
                is_valid, missing_keys = validate_agent_output(
                    parsed,
                    required_keys=["output", "next_agent"]
                )

                if not is_valid:
                    print(f"[{self.name}] missing required keys: {missing_keys}")

                    # Dodaj feedback za sledeći pokušaj
                    input_data["_error_feedback"] = (
                        f"Missing required keys: {missing_keys}. "
                        f"Your response MUST include: 'output' and 'next_agent'."
                    )
                    continue

                # 6. Validate next_agent
                next_agent = parsed.get("next_agent")
                if next_agent and next_agent != "done":
                    if next_agent not in self.next_agents:
                        print(f"[{self.name}] invalid next_agent: {next_agent}")
                        print(f"  valid options: {self.next_agents}")

                        # Auto-correct: postavi na prvi valid agent
                        if self.next_agents:
                            parsed["next_agent"] = self.next_agents[0]
                            print(f"  Auto-corrected to: {parsed['next_agent']}")


                print(f"[{self.name}] success!")
                return parsed

            except Exception as e:
                print(f"[{self.name}]error: {str(e)}")

                # Ako je poslednji pokušaj, vrati error
                if attempt == max_attempts - 1:
                    return build_error_response(
                        error_msg=str(e),
                        error_type="AGENT_EXECUTION_ERROR"
                    )

        # Max attempts reached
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
        """
        Gradi kompletan prompt za LLM.

        Kombinuje:
        - Agent identity (ime, uloga)
        - System instrukcije
        - Dostupne alate (ako ima)
        - Moguće sledeće agente
        - Conversation history
        - Trenutni input
        - Format outputa

        Args:
            input_data: Trenutni input za agenta
            conversation_history: Prethodna konverzacija

        Returns:
            Kompletan prompt string
        """

        # === AGENT IDENTITY ===
        identity_section = f"""You are {self.name}, a specialized AI agent.

YOUR ROLE: {self.role}

YOUR INSTRUCTIONS:
{self.system_prompt}
"""

        # === TOOLS SECTION (ako agent ima alate) ===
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

        # === NEXT AGENTS SECTION ===
        next_agents_section = f"""
POSSIBLE NEXT AGENTS (who you can hand off to):
{', '.join(self.next_agents) if self.next_agents else 'None - you are the final agent, use "done"'}

Choose the appropriate next agent based on your output and what needs to happen next.
"""

        # === CONVERSATION HISTORY ===
        history_section = ""
        if conversation_history:
            history_section = f"""
RECENT CONVERSATION:
{format_conversation_history(conversation_history, max_turns=2)}
"""

        # === CURRENT INPUT ===
        # Proveri da li ima error feedback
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

        # === OUTPUT FORMAT ===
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
✅ CORRECT: {"output": {...}, "next_agent": "synthesis"}
❌ WRONG: Here is the JSON: {"output": {...}}
❌ WRONG: ```json\n{"output": {...}}\n```

Your JSON response:"""

        # === COMBINE ALL SECTIONS ===
        full_prompt = f"""{identity_section}

{tools_section}

{next_agents_section}

{history_section}

{input_section}

{format_section}"""

        return full_prompt

    def _execute_tools(self, tool_calls: List[Dict]) -> List[Dict]:
        """
        Izvršava alate koje je agent pozvao.

        Args:
            tool_calls: Lista tool poziva iz LLM odgovora
                Format: [{"name": "tool_name", "arguments": {...}}]

        Returns:
            Lista rezultata: [{"tool": "name", "result": {...}}]
        """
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

            # Pozovi alat
            result = execute_tool(tool_name, arguments)

            # Log result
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

    # def __repr__(self):
    #     """String reprezentacija agenta za debugging."""
    #     return f"Agent(name='{self.name}', role='{self.role}', tools={self.tool_names})"