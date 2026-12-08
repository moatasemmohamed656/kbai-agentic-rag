from agents.query_rewriter import QueryRewriterAgent, normalize_query
from core.state import AgentState

agent = QueryRewriterAgent(llm=None)  # fallback path only

state = AgentState(
    session_id="s1",
    question="What about its deadline?",
    chat_history=[{"role": "user", "content": "What are the thesis requirements?"}],
)

result = agent.execute(state)
print("Output:", result.output)
print("Summary:", result.decision_summary)
print("Error:", result.error)