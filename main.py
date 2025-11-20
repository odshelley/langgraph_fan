"""
Simple LangGraph example with OpenAI.

This demonstrates a basic agent that can process user queries using OpenAI's GPT models.
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, MessagesState, START, END
from langchain_core.messages import HumanMessage, SystemMessage

# Load environment variables
load_dotenv()


def call_model(state: MessagesState):
    """Call the OpenAI model with the current messages."""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
    response = llm.invoke(state["messages"])
    return {"messages": [response]}


def build_graph():
    """Build a simple LangGraph workflow."""
    workflow = StateGraph(MessagesState)

    # Add nodes
    workflow.add_node("model", call_model)

    # Add edges
    workflow.add_edge(START, "model")
    workflow.add_edge("model", END)

    return workflow.compile()


def main():
    """Run the LangGraph application."""
    # Check for API key
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY not found in environment variables.")
        print("Please create a .env file with your OpenAI API key.")
        return

    # Build the graph
    app = build_graph()

    # Example usage
    messages = [
        SystemMessage(content="You are a helpful assistant."),
        HumanMessage(content="What is LangGraph and why is it useful?")
    ]

    print("Running LangGraph with OpenAI...")
    print(f"\nQuery: {messages[1].content}\n")

    # Invoke the graph
    result = app.invoke({"messages": messages})

    # Print the response
    print(f"Response: {result['messages'][-1].content}")


if __name__ == "__main__":
    main()
