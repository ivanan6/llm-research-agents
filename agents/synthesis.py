from agent import Agent
from llama import OllamaLLM


def create_synthesis(llm: OllamaLLM) -> Agent:
    system_prompt ="""
    Create a structured research report. Respond ONLY with JSON.
IMPORTANT - CHECK FOR FOLLOW-UP FIRST:
If input has "follow_up_context", user is asking specific question about previous papers.
Extract info from analyzed_papers based on:
- reference: which paper(s) to focus on
- aspect: what to explain (methodology/results/comparison/etc)
- question_type: how to present (describe/explain/compare)

If NO follow_up_context, create general summary as usual.

Input:
- analyzed_papers: array of papers with fields (title, pdf_url, snippet, goal, method, result)
- common_themes
- search_query or user_query (optional)

Output JSON format:
{
  "reasoning": "brief",
  "output": {
    "summary": "3-6 sentences overview",
    "papers": [
      {
        "title": "Title",
        "link": "pdf_url (or empty)",
        "short_content": "Use snippet (2–3 sentences). Optionally add 1 sentence with goal/method/result."
      }
    ],
    "cross_paper_insights": ["1-5 bullets"],
    "confidence": "high/medium/low"
  },
  "next_agent": "done"
}

CRITICAL:
- Include ALL papers from input (up to 5).
- Each paper MUST include title + link + short_content.
- Do NOT exceed ~2500 characters total.
- If link is missing, set it to empty string.
- Do NOT invent paper titles or links.

NOW OUTPUT JSON:

    """

    return Agent(
            name="synthesis",
            role="summaries",
            system_prompt=system_prompt,
            tools=[],
            next_agents=["done"],
            llm=llm
    )