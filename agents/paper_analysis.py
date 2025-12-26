# agents/paper_analysis.py
"""
Paper Analysis Agent - Agent 3

Uloga: Sistematski analizira naučne radove.

Input:
    - papers: lista radova od literature_search agenta
    - search_query: originalni upit (za kontekst)

Output:
    - analyzed_papers: lista radova sa strukturiranom analizom
    - common_themes: zajedničke teme kroz radove
    - knowledge_gaps: identifikovani nedostaci u znanju
    - needs_more_papers: da li treba dodatnih radova

Next agents:
    - synthesis: ako je dovoljno informacija za odgovor
    - literature_search: ako treba više radova

Tools:
    - wiki_summary: za dodatne informacije o konceptima iz radova
"""

from agent import Agent
from llama import OllamaLLM


# def create_paper_analysis(llm: OllamaLLM) -> Agent:
#     """
#     Kreira Paper Analysis agenta.
#
#     Args:
#         llm: Deljeni LLM instance
#
#     Returns:
#         Agent instanca sa wiki_summary alatom
#     """
#
#
#     system_prompt = """Analyze papers briefly. Respond ONLY with JSON!
#
#     Input: papers array
#
#     For each paper, extract from abstract:
#     - goal (1 sentence)
#     - method (1 sentence)
#     - result (1 sentence)
#
#     JSON format:
#     {
#       "reasoning": "brief",
#       "output": {
#         "analyzed_papers": [
#           {"title": "from input", "goal": "one sentence", "method": "one sentence", "result": "one sentence"}
#         ],
#         "common_themes": ["theme1"]
#       },
#       "next_agent": "synthesis"
#     }
#
#     Example:
#     {"reasoning": "Analyzed", "output": {"analyzed_papers": [{"title": "Paper A", "goal": "Improve TF-IDF", "method": "Subword tokenization", "result": "85% accuracy"}], "common_themes": ["TF-IDF variants"]}, "next_agent": "synthesis"}
#
#     CRITICAL: Keep all strings SHORT - one sentence max!
#
#     NOW OUTPUT JSON:"""
#
#     return Agent(
#             name="paper_analysis",
#             role="analyzing papers",
#             system_prompt=system_prompt,
#             tools=[],  # UKLONI wiki_summary - komplikuje!
#             next_agents=["synthesis", "literature_search"],
#             llm=llm
#     )
#
# from agent import Agent
# from llama import OllamaLLM


def create_paper_analysis(llm: OllamaLLM) -> Agent:
    """
    Kreira Paper Analysis agenta.

    Args:
        llm: Deljeni LLM instance

    Returns:
        Agent instanca sa wiki_summary alatom
    """

    system_prompt = """Analyze papers briefly. Respond ONLY with JSON!

Input: papers array

For each paper, extract from abstract:
- goal (1 sentence)
- method (1 sentence)  
- result (1 sentence)

=== OPTIONAL: Wiki Tool ===
If paper mentions IMPORTANT technical term/technique you don't know:
- Call wiki_summary(topic) to get brief explanation
- Add wiki info to that paper's analysis
- Max 1-2 wiki calls per run

JSON format:
{
  "reasoning": "brief",
  "tool_calls": [  // OPTIONAL - only if calling wiki
    {"name": "wiki_summary", "arguments": {"topic": "technical term"}}
  ],
  "output": {
    "analyzed_papers": [
      {"title": "from input", "goal": "one sentence", "method": "one sentence", "result": "one sentence"}
    ],
    "common_themes": ["theme1"]
  },
  "next_agent": "synthesis"
}

Example 1 - WITHOUT tool (existing behavior):
{"reasoning": "Analyzed", "output": {"analyzed_papers": [{"title": "Paper A", "goal": "Improve TF-IDF", "method": "Subword tokenization", "result": "85% accuracy"}], "common_themes": ["TF-IDF variants"]}, "next_agent": "synthesis"}

Example 2 - WITH wiki tool (new behavior):
{"reasoning": "Need context on MDP", "tool_calls": [{"name": "wiki_summary", "arguments": {"topic": "Markov Decision Process", "sentences": 2}}], "output": {"analyzed_papers": [{"title": "Paper X", "goal": "Clinical decisions", "method": "Markov Decision Process", "result": "Improved outcomes"}], "common_themes": ["MDP"]}, "next_agent": "synthesis"}

CRITICAL: 
- Keep all strings SHORT - one sentence max!
- Wiki is OPTIONAL - only for unclear terms
- Default behavior: analyze without wiki (like before)

NOW OUTPUT JSON:"""

    return Agent(
        name="paper_analysis",
        role="analyzing papers",
        system_prompt=system_prompt,
        tools=["wiki_summary"],  # ← DODAJ TOOL!
        next_agents=["synthesis", "literature_search"],
        llm=llm
    )