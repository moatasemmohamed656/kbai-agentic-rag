from agents.planner import PlannerAgent
from core.state import AgentState

state = AgentState(
    session_id="s1",
    question="What is the thesis deadline for masters students? What are the defense requirements?",
    route="knowledge",
    complexity="complex",
)
result = PlannerAgent(llm=None).execute(state)
print(result.output)
print(result.decision_summary)
print(result.error)