"""
Simple working fan-out/fan-in pattern.
- Parallel: Score all themes at once
- Sequential: Generate recommendations (after all scores collected)
- Collect: Display all results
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


def generate_themes(state: State):
    """Generate themes from query."""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
    prompt = f"Generate 2-3 themes for: {state['query']}\nOne per line, no numbering."
    response = llm.invoke(prompt)

    themes = [line.strip() for line in response.content.split('\n') if line.strip()]
    print(f"\n[1] Generated {len(themes)} themes: {themes}")
    return {"themes": themes}


def fan_out_scoring(state: State):
    """Fan out to score each theme in parallel."""
    print(f"\n[2] Fanning out to score {len(state['themes'])} themes in parallel...")
    return [Send("score_theme", {"theme": theme, "query": state["query"]})
            for theme in state["themes"]]


def score_theme(state: dict):
    """Score a single theme."""
    theme = state["theme"]
    query = state["query"]

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
    response = llm.invoke(
        f"Rate relevance of '{theme}' to '{query}'.\n"
        f"Format:\nScore: X\nExplanation: Y"
    )

    # Parse response
    content = response.content
    score_line = [l for l in content.split('\n') if 'Score:' in l][0]
    score = int(''.join(filter(str.isdigit, score_line)))

    explanation_line = [l for l in content.split('\n') if 'Explanation:' in l]
    explanation = explanation_line[0].split(':', 1)[1].strip() if explanation_line else ""

    print(f"   [score] {theme}: {score}/100")

    return {"scores": [{
        "theme": theme,
        "score": score,
        "explanation": explanation
    }]}


def generate_all_recommendations(state: State):
    """Generate recommendations for all scored themes (sequential)."""
    print(f"\n[3] Generating recommendations for {len(state['scores'])} themes...")

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

    results = []
    for score_data in state["scores"]:
        theme = score_data["theme"]
        score = score_data["score"]

        response = llm.invoke(
            f"Provide 2-3 recommendations for: {theme} (relevance: {score}/100)"
        )

        results.append({
            **score_data,
            "recommendations": response.content
        })
        print(f"   [rec] {theme}")

    # Sort by score
    results.sort(key=lambda x: x["score"], reverse=True)

    # Display
    print("\n" + "="*60)
    print("FINAL RESULTS")
    print("="*60)
    for i, r in enumerate(results, 1):
        print(f"\n{i}. {r['theme']} ({r['score']}/100)")
        print(f"   {r['explanation']}")
        print(f"   Recommendations: {r['recommendations'][:150]}...")

    return state


# Build graph
workflow = StateGraph(State)
workflow.add_node("generate_themes", generate_themes)
workflow.add_node("score_theme", score_theme)
workflow.add_node("generate_recommendations", generate_all_recommendations)

workflow.add_edge(START, "generate_themes")
workflow.add_conditional_edges("generate_themes", fan_out_scoring, ["score_theme"])
workflow.add_edge("score_theme", "generate_recommendations")
workflow.add_edge("generate_recommendations", END)

app = workflow.compile()

if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY not found")
    else:
        app.invoke({
            "query": "How can we improve our mobile app to increase user retention?",
            "themes": [],
            "scores": []
        })
