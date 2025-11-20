"""
Dynamic Fan-Out/Fan-In Pattern with LangGraph

Demonstrates how to dynamically spawn N parallel paths based on runtime output,
chain multiple nodes in each parallel path, then collect results at a final node.

Example: Generate N themes → score each theme → generate recommendations → collect
(All scoring and recommendation steps happen in parallel)
"""

import os
import time
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END, START
from langgraph.types import Send
from typing import TypedDict, Annotated
import operator

# Load environment variables
load_dotenv()


def merge_dicts(left: dict, right: dict) -> dict:
    """Merge two dictionaries for state reduction."""
    return {**left, **right}


class State(TypedDict):
    """Overall state that flows through the graph."""
    query: str
    themes: list[str]
    scores: Annotated[list[dict], operator.add]  # List of all scored themes
    recommendations: Annotated[list[dict], operator.add]  # List of all recommendations

def generate_themes(state: State) -> dict:
    """
    Generate N themes from the user query.
    N is dynamic - depends on LLM output.
    """
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

    prompt = f"""
    Based on this user query: "{state['query']}"

    Generate 2-3 key themes that should be analyzed.
    Return ONLY the themes, one per line, no numbering or extra text.

    Example output:
    Data privacy concerns
    User experience optimization
    """

    response = llm.invoke(prompt)

    # Parse themes from LLM output
    themes = [line.strip() for line in response.content.split('\n') if line.strip()]
    print(f"[generate_themes] Generated {len(themes)} themes: {themes}")
    return {"themes": themes}


def continue_to_score(state: State) -> list[Send]:
    """
    Fan-out: Create N parallel paths, one for each theme.
    Returns a list of Send objects - LangGraph executes them in parallel.
    Each path will go through: score_theme → generate_recommendations
    """
    print(f"[continue_to_score] Fanning out to {len(state['themes'])} parallel paths")
    return [
        Send("score_theme", {"theme": theme, "query": state["query"]})
        for theme in state["themes"]
    ]


def score_theme(state: dict) -> dict:
    """
    Worker node: Score a single theme's semantic relevance to the query.
    This runs N times in parallel (once per theme).
    """
    theme = state["theme"]
    query = state["query"]

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)

    prompt = f"""Rate the semantic relevance of this theme to the user query.

    User Query: "{query}"
    Theme: "{theme}"

    Provide a relevance score from 0-100 and a brief explanation.
    Format your response as:
    Score: [number]
    Explanation: [your explanation]
    """

    response = llm.invoke(prompt)

    # Parse score
    content = response.content
    score_line = [line for line in content.split('\n') if 'Score:' in line][0]
    score = int(''.join(filter(str.isdigit, score_line)))

    explanation_line = [line for line in content.split('\n') if 'Explanation:' in line]
    explanation = explanation_line[0].replace('Explanation:', '').strip() if explanation_line else ""

    result = {
        "theme": theme,
        "score": score,
        "explanation": explanation
    }

    print(f"[score] Scored '{theme}': {score}/100")

    return {"scores": [result]}


def generate_recommendations(state: dict) -> dict:
    """
    Worker node: Generate actionable recommendations for the scored theme.
    This ALSO runs N times in parallel (once per theme), chained after score_theme.
    """
    # Get the score from this execution's isolated state (will only have one)
    score_data = state["scores"][0]
    theme = score_data["theme"]
    score = score_data["score"]

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

    prompt = f"""Based on this theme and its relevance score, provide 2-3 actionable recommendations.

Theme: "{theme}"
Relevance Score: {score}/100

Provide practical, specific recommendations. Be concise."""

    response = llm.invoke(prompt)

    # Create recommendation result with all score data plus recommendations
    recommendation_data = {
        **score_data,
        "recommendations": response.content
    }

    print(f"[recommendation] Generated recommendations for '{theme}'")
    return {"recommendations": [recommendation_data]}


def collect_results(state: State) -> dict:
    """
    Fan-in: All parallel paths converge here.
    State["recommendations"] contains all results from parallel executions.
    """
    recs = state["recommendations"]
    print(f"\n[collect_results] Collecting {len(recs)} results")

    # Sort by score
    sorted_recs = sorted(recs, key=lambda x: x["score"], reverse=True)

    # Print results
    print("\n" + "="*60 + "\nFINAL RESULTS\n" + "="*60)
    for i, result in enumerate(sorted_recs, 1):
        print(f"\n{i}. {result['theme']} (Score: {result['score']}/100)")
        print(f"   {result['explanation']}")
        print(f"   Recommendations: {result.get('recommendations', 'N/A')}")

    return state


def build_graph():
    """Build the LangGraph workflow with dynamic fan-out/fan-in and chained parallel nodes."""
    workflow = StateGraph(State)

    # Add nodes
    workflow.add_node("generate_themes", generate_themes)
    workflow.add_node("score_theme", score_theme)  # Runs N times in parallel
    workflow.add_node("generate_recommendations", generate_recommendations)  # ALSO runs N times in parallel
    workflow.add_node("collect", collect_results)

    # Add edges
    workflow.add_edge(START, "generate_themes")

    # Conditional edge that fans out - returns list of Send objects
    workflow.add_conditional_edges(
        "generate_themes",
        continue_to_score,
        ["score_theme"]  # All Sends target this node
    )

    # Chain: each parallel path goes score_theme → generate_recommendations
    # Theme data flows through current_theme_data field
    workflow.add_edge("score_theme", "generate_recommendations")

    # All parallel recommendation paths converge at collect
    workflow.add_edge("generate_recommendations", "collect")
    workflow.add_edge("collect", END)

    return workflow.compile()


def main():
    """Run the dynamic fan-out/fan-in example."""
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY not found in environment variables.")
        return

    app = build_graph()
    query = "How can we improve our mobile app to increase user retention and reduce churn?"

    initial_state = {
        "query": query,
        "themes": [],
        "scores": [],
        "recommendations": []
    }

    app.invoke(initial_state)


if __name__ == "__main__":
    main()
