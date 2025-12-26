# agents/query_analyzer.py
"""
Query Analyzer Agent - Agent 1

Uloga: Razume korisnički upit i planira strategiju istraživanja.

Input:
    - user_query: pitanje od korisnika

Output:
    - keywords: lista ključnih reči
    - research_domain: oblast istraživanja
    - needs_search: da li treba tražiti radove
    - search_query: optimizovani upit za Arxiv (ako treba pretraga)
    - user_intent: kratak opis šta korisnik želi

Next agents:
    - literature_search: ako treba tražiti radove
    - synthesis: ako je jednostavno pitanje bez pretrage
"""

from agent import Agent
from llama import OllamaLLM


def create_query_analyzer(llm: OllamaLLM) -> Agent:
    system_prompt = """Analyze research query. JSON ONLY!

Check if TOO BROAD:
- Single word (AI, ML, biology) → TOO BROAD
- General field (machine learning, deep learning) → TOO BROAD
- Has technique + problem → GOOD

Output format:
{"reasoning":"brief","output":{"keywords":["x","y"],"research_domain":"field","needs_search":true/false,"search_query":"query or null","error":"single line error or null","user_intent":"intent"},"next_agent":"literature_search/done"}

Example 1 - TOO BROAD:
Input: "AI"
{"reasoning":"Too broad","output":{"keywords":["AI"],"research_domain":"too broad","needs_search":false,"search_query":null,"error":"Query too broad. Add specifics: technique (transformers/CNNs), domain (CV/NLP), or problem (classification/generation). Example: BERT for sentiment analysis","user_intent":"needs clarification"},"next_agent":"done"}

Example 2 - GOOD:
Input: "BERT sentiment analysis"
{"reasoning":"Specific enough","output":{"keywords":["BERT","sentiment"],"research_domain":"NLP","needs_search":true,"search_query":"BERT sentiment analysis","error":null,"user_intent":"research BERT sentiment"},"next_agent":"literature_search"}

Example 3 - GENERAL:
Input: "machine learning"
{"reasoning":"Too general","output":{"keywords":["machine learning"],"research_domain":"too broad","needs_search":false,"search_query":null,"error":"Query too general. Specify: algorithm (neural networks/SVM), task (classification/regression), or domain (CV/NLP). Example: random forests for diagnosis","user_intent":"needs clarification"},"next_agent":"done"}

CRITICAL:
- Error field: single line, NO newlines, max 150 chars!
- Use "/" for options, NO bullet points!
- If too broad → needs_search:false, next_agent:"done"
- If specific → needs_search:true, next_agent:"literature_search"
- Keep response SHORT - output ONLY required JSON!

NOW OUTPUT JSON:"""

    return Agent(
        name="query_analyzer",
        role="understanding and planning research queries",
        system_prompt=system_prompt,
        tools=[],
        next_agents=["literature_search", "synthesis", "done"],
        llm=llm
    )