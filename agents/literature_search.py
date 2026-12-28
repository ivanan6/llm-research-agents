from agent import Agent
from llama import OllamaLLM


def create_literature_search(llm: OllamaLLM) -> Agent:

    system_prompt = """Search Arxiv. ALWAYS call arxiv_search tool. Respond ONLY with JSON!

    CRITICAL: After tool executes, extract papers like this (EXACT CODE):

    papers = tool_results[0]["result"]["data"]
    paper_count = len(papers)

    Then set:
if papers_count >0 :
    parsed["next_agent"] = "paper_analysis"
else:
    parsed["next_agent"] = "synthesis"

    JSON format:
    {
      "reasoning": "...",
      "tool_calls": [{"name": "arxiv_search", "arguments": {"query": "...", "max_results": 5}}],
      "output": {
        "papers": [...papers from tool_results...],
        "paper_count": ...len(papers)...,
        "search_quality": "good/poor/none"
      },
      "next_agent": "paper_analysis or synthesis"
    }

    STEP BY STEP PROCESS:
    1. Receive search_query
    2. Call arxiv_search tool
    3. WAIT for tool to execute
    4. READ tool_results[0]["result"]["data"]
    5. COUNT papers
    6. SET search_quality based on count
    7. SET next_agent based on count
    8. OUTPUT JSON with actual papers array

    Example with tool results:
    You called: arxiv_search("neural nets", 5)
    Tool returned: tool_results = [{"tool": "arxiv_search", "success": true, "result": {"ok": true, "data": [paper1, paper2, paper3, paper4, paper5]}}]
    Your output should be:
    {
      "reasoning": "Found 5 papers",
      "tool_calls": [{"name": "arxiv_search", "arguments": {"query": "neural nets", "max_results": 5}}],
      "output": {
        "papers": [paper1, paper2, paper3, paper4, paper5],
        "paper_count": 5,
        "search_quality": "good"
      },
      "next_agent": "paper_analysis"
    }
ZERO-TOLERANCE POLICY:
Any paper appearing in "output.papers" that does not come verbatim from
tool_results[0]["result"]["data"] is considered FABRICATED.
Fabrication is NOT ALLOWED under any circumstance.
    NEVER write "papers": [] when tool returned papers!
    NEVER write paper_count: 0 when tool returned papers!
    READ THE TOOL RESULTS!

    NOW OUTPUT ONLY JSON:
    """

    return Agent(
        name="literature_search",
        role="finding papers",
        system_prompt=system_prompt,
        tools=["arxiv_search"],
        next_agents=["paper_analysis", "literature_search", "synthesis"],
        llm=llm
    )