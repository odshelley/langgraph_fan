"""
Clean map-reduce pattern with LangGraph.
Two-stage: 1) Score themes in parallel, 2) Generate recommendations in parallel.
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END, START
from langgraph.types import Send
from typing import TypedDict, Annotated
import operator

load_dotenv()


class State(TypedDict):
    query: str
    themes: list[str]
    scores: Annotated[list[dict], operator.add]
    recommendations: Annotated[list[dict], operator.add]


def generate_themes(state: State):
    llm = ChatOpenAI(model="gpt-4o-mini")
    response = llm.invoke(f"Generate 2-3 key themes for: {state['query']}\nOne per line, no numbering.")
    themes = [line.strip() for line in response.content.split('\n') if line.strip()]
    print(f"Generated {len(themes)} themes")
    return {"themes": themes}


def fan_out_scoring(state: State):
    """Fan out to score each theme."""
    return [Send("score_theme", {"theme": theme, "query": state["query"]}) for theme in state["themes"]]


def score_theme(state: dict):
    """Score a single theme."""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
    response = llm.invoke(f"Rate relevance of '{state['theme']}' to '{state['query']}'. Format: Score: X\nExplanation: Y")

    score = int(''.join(filter(str.isdigit, [l for l in response.content.split('\n') if 'Score:' in l][0])))
    explanation = [l for l in response.content.split('\n') if 'Explanation:' in l][0].split(':', 1)[1].strip()

    print(f"Scored: {state['theme']} = {score}/100")
    return {"scores": [{"theme": state['theme'], "score": score, "explanation": explanation}]}


def fan_out_recommendations(state: State):
    """After all scores collected, fan out to generate recommendations."""
    return [Send("generate_recommendation", {"score_data": score}) for score in state["scores"]]


def generate_recommendation(state: dict):
    """Generate recommendations for one scored theme."""
    score_data = state["score_data"]
    llm = ChatOpenAI(model="gpt-4o-mini")
    response = llm.invoke(f"Provide 2-3 recommendations for: {score_data['theme']} (score: {score_data['score']}/100)")

    print(f"Generated recommendations for: {score_data['theme']}")
    return {"recommendations": [{**score_data, "recommendations": response.content}]}


def collect(state: State):
    """Final collection and display."""
    sorted_recs = sorted(state["recommendations"], key=lambda x: x["score"], reverse=True)
    print("\n" + "="*60)
    for i, r in enumerate(sorted_recs, 1):
        print(f"\n{i}. {r['theme']} ({r['score']}/100)")
        print(f"   {r['explanation']}")
        print(f"   {r['recommendations'][:200]}...")
    return state


# Build graph
workflow = StateGraph(State)
workflow.add_node("generate_themes", generate_themes)
workflow.add_node("score_theme", score_theme)
workflow.add_node("generate_recommendation", generate_recommendation)
workflow.add_node("collect", collect)

workflow.add_edge(START, "generate_themes")
workflow.add_conditional_edges("generate_themes", fan_out_scoring, ["score_theme"])
workflow.add_conditional_edges("score_theme", fan_out_recommendations, ["generate_recommendation"])
workflow.add_edge("generate_recommendation", "collect")
workflow.add_edge("collect", END)

app = workflow.compile()

if __name__ == "__main__":
    app.invoke({
        "query": "How can we improve our mobile app to increase user retention?",
        "themes": [],
        "scores": [],
        "recommendations": []
    })
