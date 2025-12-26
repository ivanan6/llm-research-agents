# system.py
"""
Agent System Orchestrator

Upravlja sistemom od 4 agenta sa dinamičkom primopredajom.

Agents:
1. query_analyzer - Analizira upite i planira
2. literature_search - Pretražuje Arxiv (sa alatom)
3. paper_analysis - Analizira radove (sa alatom)
4. synthesis - Kreira izveštaje

Handoff flow:
- Svaki agent odlučuje sledećeg na osnovu svog outputa
- Nema centralnog supervisora
- Dinamička primopredaja bazirana na kontekstu
"""

import json
from typing import Dict, List, Optional

from agent import Agent
from llama import OllamaLLM
from agents import (
    create_query_analyzer,
    create_literature_search,
    create_paper_analysis,
    create_synthesis
)


class AgentSystem:
    """
    Orchestrator za sistem LLM agenata.

    Upravlja izvršavanjem agenata, primopredajom, i conversation history.
    """

    def __init__(self, llm: OllamaLLM = None):
        """
        Inicijalizuje agent sistem.

        Args:
            llm: LLM instanca (deljeno između svih agenata)
        """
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
        """
        Pokreće agent sistem sa dinamičkom primopredajom.

        Args:
            user_query: Pitanje od korisnika
            max_iterations: Maksimalan broj agent transitions ( infinite loops)
            start_agent: Prvi agent (default: query_analyzer)

        Returns:
            Final output dictionary sa summary-jem i metadatama
        """
        print("\n" + "-" * 70)
        print("starting system")
        print("-" * 70)
        print(f"User Query: {user_query}")
        print(f"Start Agent: {start_agent}")
        print(f"Max Iterations: {max_iterations}")
        print("-" * 70)

        # Reset history za novi run
        # self.conversation_history = []
        agent_call_count = {}

        current_agent_name = start_agent
        current_input = {"user_query": user_query}
        iteration = 0

        while iteration < max_iterations:
            iteration += 1
            if current_agent_name in agent_call_count:
                agent_call_count[current_agent_name] += 1
                # Ako isti agent pozvan 3+ puta zaredom → STOP
                # if agent_call_count[current_agent_name] >= 3:
                #     print(
                #         f"\n⚠️  LOOP DETECTED: {current_agent_name} called {agent_call_count[current_agent_name]} times!")
                #     print("Forcing handoff to synthesis...")
                #     current_agent_name = "synthesis"
                #     current_input = {
                #         "error_recovery": True,
                #         "previous_error": f"Loop detected in {current_agent_name}",
                #         "original_query": user_query
                #     }
                #     agent_call_count = {}  # Reset counter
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

            # Uzmi trenutnog agenta
            agent = self.agents[current_agent_name]

            # Izvršavanje agenta
            try:
                result = agent.run(current_input, self.conversation_history)
            except Exception as e:
                print(f"\nerror {current_agent_name}: {str(e)}")
                return self._build_error_result(str(e), iteration)

            # dodavanje u istoriju
            self.conversation_history.append({
                "iteration": iteration,
                "agent": current_agent_name,
                "input": current_input,
                "output": result.get("output", {}),
                "next_agent": result.get("next_agent")
            })

            # Prikaži output summary
            self._print_agent_summary(current_agent_name, result)

            # Proveri za greške
            if "error" in result or result.get("ok") == False:
                error_msg = result.get("error", "Unknown error")
                print(f"\nagent returned error: {error_msg}")


                # if self._can_recover(current_agent_name):
                #     recovery_agent = self._get_recovery_agent(current_agent_name)
                #     print(f"attempting recovery → {recovery_agent}")
                #     current_agent_name = recovery_agent
                #     current_input = {
                #         "error_recovery": True,
                #         "previous_error": error_msg,
                #         "original_query": user_query
                #     }
                #     continue
                # else:
                #     print("cannot recover. Ending execution.")
                #     return self._build_error_result(error_msg, iteration)

            # Uzmi next_agent
            next_agent = result.get("next_agent")


            # Proveri da li smo gotovi
            if not next_agent or next_agent == "done":
                print(f"\n{'-' * 70}")
                print("completed successfully")
                print(f"{'-' * 70}")
                print(f"Total iterations: {iteration}")
                print(f"Agents executed: {[h['agent'] for h in self.conversation_history]}")

                return self._build_success_result(result, iteration)

            # Validacija next_agent
            # if next_agent not in self.agents:
            #     print(f"\n invalid next_agent: '{next_agent}'")
            #     print(f"valid options: {list(self.agents.keys())}")
            #
            #     # Auto-correction: idi na synthesis kao fallback
            #     print("auto-correcting to 'synthesis' as fallback")
            #     next_agent = "synthesis"

            # Priprema za sledeći agent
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

        # Specifični summaries za svaki agent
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

    # def _can_recover(self, failed_agent: str) -> bool:
    #     """
    #     Određuje da li sistem može da se oporavi od greške.
    #
    #     Args:
    #         failed_agent: Ime agenta koji je pao
    #
    #     Returns:
    #         True ako postoji recovery strategija
    #     """
    #     # Synthesis agent je poslednji - ne može dalje
    #     if failed_agent == "synthesis":
    #         return False
    #
    #     # Ostali agenti mogu pokušati recovery
    #     return True

    # def _get_recovery_agent(self, failed_agent: str) -> str:
    #     """
    #     Vraća agent za recovery.
    #
    #     Args:
    #         failed_agent: Ime agenta koji je pao
    #
    #     Returns:
    #         Ime recovery agenta
    #     """
    #     # Default recovery strategija: idi na synthesis da objasni problem
    #     recovery_map = {
    #         "query_analyzer": "synthesis",
    #         "literature_search": "synthesis",
    #         "paper_analysis": "synthesis",
    #     }
    #
    #     return recovery_map.get(failed_agent, "synthesis")

    def _build_success_result(self, final_result: Dict, iterations: int) -> Dict:
        """Kreira strukturiran success result."""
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
        """
        Vraća human-readable summary konverzacije.

        Args:
            include_full_output: Da li uključiti kompletan output (može biti dugačko)

        Returns:
            Formatiran string
        """
        if not self.conversation_history:
            return "No conversation history."

        summary = "\n" + "=" * 70 + "\n"
        summary += "CONVERSATION SUMMARY\n"
        summary += "=" * 70 + "\n\n"

        for turn in self.conversation_history:
            summary += f"[Iteration {turn['iteration']}] Agent: {turn['agent']}\n"
            summary += f"  Next: {turn.get('next_agent', 'N/A')}\n"

            if include_full_output:
                output_str = json.dumps(turn['output'], indent=4)
                summary += f"  Output:\n{output_str}\n"

            summary += "\n"

        summary += "=" * 70 + "\n"
        return summary

    # def save_conversation(self, filepath: str):
    #     """
    #     Čuva conversation history u JSON fajl.
    #
    #     Args:
    #         filepath: Putanja do fajla (npr. "conversation.json")
    #     """
    #     with open(filepath, 'w', encoding='utf-8') as f:
    #         json.dump({
    #             "conversation_history": self.conversation_history,
    #             "total_iterations": len(self.conversation_history)
    #         }, f, indent=2, ensure_ascii=False)
    #
    #     print(f"💾 Conversation saved to: {filepath}")

    def reset(self):

        self.conversation_history = []
        print("conversation history reset")

    # def __repr__(self):
    #     """String reprezentacija sistema."""
    #     return f"AgentSystem(agents={list(self.agents.keys())}, history_length={len(self.conversation_history)})"