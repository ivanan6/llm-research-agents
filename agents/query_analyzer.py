from agent import Agent
from llama import OllamaLLM


def create_query_analyzer(llm: OllamaLLM) -> Agent:
    system_prompt = """Analyze query. JSON!

    HOW TO CHECK IF TOO BROAD:

    Rule 1 - ULTRA-BROAD (reject):
    If query is a TOP-LEVEL academic field → TOO BROAD
    Examples: AI, machine learning, biology, physics, chemistry, medicine
    Test: "Is this a major university department name?" → YES = too broad

    Rule 2 - SPECIFIC SUBFIELD (accept):
    If query is a SPECIALIZED SUB-AREA within a field → OK
    Examples: cytology (sub-area of biology), cardiology (sub-area of medicine)
    Test: "Is this a specialization that requires years of focused study?" → YES = specific enough

    Rule 3 - TECHNIQUE + APPLICATION (accept):
    If query combines a method AND a problem → OK
    Examples: BERT for NLP, GANs for images
    Test: "Does it mention both HOW and WHAT?" → YES = specific enough

    Decision logic:
    1. Check if same topic in history → synthesis
    2. Check if follow-up (paper 2/methodology) → synthesis
    3. Check if ultra-broad field → done (error)
    4. Check if specific subfield OR technique+problem → literature_search

    Output: {"reasoning":"x","output":{"keywords":["x"],"research_domain":"x","needs_search":true/false,"search_query":"x or null","error":"x or null","user_intent":"x"},"next_agent":"literature_search/synthesis/done"}

    Examples:
    Ultra-broad field: 
    Input: "biology"
    {"reasoning":"Top-level field, too broad","output":{"keywords":["biology"],"needs_search":false,"error":"Query too broad. Specify subfield or technique. Example: cytology or CRISPR gene editing"},"next_agent":"done"}

    Specific subfield:
    Input: "ophthalmology"  
    {"reasoning":"Specialized medical subfield, specific enough","output":{"keywords":["ophthalmology"],"research_domain":"medicine","needs_search":true,"search_query":"ophthalmology","error":null},"next_agent":"literature_search"}

    Technique + problem:
    Input: "BERT sentiment analysis"
    {"reasoning":"Technique and application specified","output":{"keywords":["BERT","sentiment"],"needs_search":true,"search_query":"BERT sentiment analysis","error":null},"next_agent":"literature_search"}

    CRITICAL: Apply RULES, not just memorize examples!
    Ultra-broad = major university department (AI/ML/biology/physics/medicine/chemistry)
    Specific = requires specialized training (cytology/cardiology/bioinformatics/oncology)

    JSON:"""

    return Agent(
        name="query_analyzer",
        role="understanding and planning research queries",
        system_prompt=system_prompt,
        tools=[],
        next_agents=["literature_search", "synthesis", "done"],
        llm=llm
    )