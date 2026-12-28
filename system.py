import json
from typing import Dict, List

from agent import Agent
from llama import OllamaLLM
from agents import (
    create_query_analyzer,
    create_literature_search,
    create_paper_analysis,
    create_synthesis
)


class AgentSystem:

    def __init__(self, llm: OllamaLLM = None):

        self.llm = llm or OllamaLLM()
        self.agents: Dict[str, Agent] = {}
        self.conversation_history: List[Dict] = []

        self._register_agents()

        print(f"Agent System initialized with {len(self.agents)} agents")

    def _register_agents(self):
        print("registering agents...")

        agents_to_register = [
            create_query_analyzer(self.llm),
            create_literature_search(self.llm),
            create_paper_analysis(self.llm),
            create_synthesis(self.llm)
        ]


        for agent in agents_to_register:
            self.agents[agent.name] = agent
            print(f"{agent.name}")
            print(f"  - Tools: {agent.tool_names or 'None'}")
            print(f"  - Next agents: {agent.next_agents}")

    def run(
            self,
            user_query: str,
            max_iterations: int = 10,
            start_agent: str = "query_analyzer"
    ) -> Dict:
        print("\n" + "-" * 70)
        print("starting system")
        print("-" * 70)
        print(f"User Query: {user_query}")
        print(f"Start Agent: {start_agent}")
        print(f"Max Iterations: {max_iterations}")
        print("-" * 70)

        agent_call_count = {}

        current_agent_name = start_agent
        current_input = {"user_query": user_query}
        iteration = 0

        while iteration < max_iterations:
            iteration += 1
            if current_agent_name in agent_call_count:
                agent_call_count[current_agent_name] += 1
            else:
                agent_call_count[current_agent_name] = 1
            print(f"\n{'─' * 70}")
            print(f"iteration {iteration}/{max_iterations}")
            print(f"current Agent: {current_agent_name}")
            print(f"{'─' * 70}")

            if current_agent_name not in self.agents:
                print(f"\nerror: Agent '{current_agent_name}' not found!")
                print(f"Available agents: {list(self.agents.keys())}")
                return self._build_error_result(
                    f"Agent '{current_agent_name}' does not exist",
                    iteration
                )

            agent = self.agents[current_agent_name]

            try:
                result = agent.run(current_input, self.conversation_history)
            except Exception as e:
                print(f"\nerror {current_agent_name}: {str(e)}")
                return self._build_error_result(str(e), iteration)

            self.conversation_history.append({
                "iteration": iteration,
                "agent": current_agent_name,
                "input": current_input,
                "output": result.get("output", {}),
                "next_agent": result.get("next_agent")
            })

            self._print_agent_summary(current_agent_name, result)

            if "error" in result or result.get("ok") == False:
                error_msg = result.get("error", "Unknown error")
                print(f"\nagent returned error: {error_msg}")

            next_agent = result.get("next_agent")


            if not next_agent or next_agent == "done":
                print(f"\n{'-' * 70}")
                print("completed successfully")
                print(f"{'-' * 70}")
                print(f"Total iterations: {iteration}")
                print(f"Agents executed: {[h['agent'] for h in self.conversation_history]}")

                return self._build_success_result(result, iteration)

            print(f"\nhandoff: {current_agent_name} → {next_agent}")

            current_agent_name = next_agent
            current_input = result.get("output", {})

        print(f"\n{'=' * 70}")
        print("max iteration reached")
        print(f"{'=' * 70}")

        return self._build_error_result(
            f"System exceeded maximum iterations ({max_iterations})",
            iteration
        )

    def _print_agent_summary(self, agent_name: str, result: Dict):

        print(f"\noutput from {agent_name}:")

        output = result.get("output", {})

        if agent_name == "query_analyzer":
            print(f"  Keywords: {output.get('keywords', [])}")
            print(f"  Needs search: {output.get('needs_search')}")
            print(f"  Search query: {output.get('search_query')}")

        elif agent_name == "literature_search":
            print(f"  Papers found: {output.get('paper_count', 0)}")
            print(f"  Search quality: {output.get('search_quality')}")
            if output.get('papers'):
                print(f"  First paper: {output['papers'][0].get('title', 'N/A')[:50]}...")

        elif agent_name == "paper_analysis":
            print(f"  Papers analyzed: {len(output.get('analyzed_papers', []))}")
            print(f"  Common themes: {len(output.get('common_themes', []))}")
            print(f"  Needs more papers: {output.get('needs_more_papers')}")

        elif agent_name == "synthesis":
            summary = output.get('summary', '')
            print(f"  Summary length: {len(summary)} chars")
            print(f"  Papers cited: {output.get('papers_cited', [])}")
            print(f"  Confidence: {output.get('confidence')}")

        print(f"  Next agent: {result.get('next_agent')}")

    def _build_success_result(self, final_result: Dict, iterations: int) -> Dict:
        return {
            "success": True,
            "iterations": iterations,
            "agents_executed": [h["agent"] for h in self.conversation_history],
            "final_output": final_result.get("output", {}),
            "conversation_history": self.conversation_history
        }

    def _build_error_result(self, error_msg: str, iterations: int) -> Dict:
        return {
            "success": False,
            "error": error_msg,
            "iterations": iterations,
            "agents_executed": [h["agent"] for h in self.conversation_history],
            "conversation_history": self.conversation_history
        }

    def get_conversation_summary(self, include_full_output: bool = False) -> str:
        if not self.conversation_history:
            return "No conversation history."

        summary = "\n" + "-" * 70 + "\n"
        summary += "CONVERSATION SUMMARY\n"
        summary += "-" * 70 + "\n\n"

        for turn in self.conversation_history:
            summary += f"[Iteration {turn['iteration']}] Agent: {turn['agent']}\n"
            summary += f"  Next: {turn.get('next_agent', 'N/A')}\n"

            if include_full_output:
                output_str = json.dumps(turn['output'], indent=4)
                summary += f"  Output:\n{output_str}\n"

            summary += "\n"

        summary += "-" * 70 + "\n"
        return summary

    def reset(self):

        self.conversation_history = []
        print("conversation history reset")
