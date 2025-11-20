# LangGraph OpenAI Test

A simple project for testing LangGraph functionality with OpenAI API calls.

## Overview

This project demonstrates how to build a basic LangGraph workflow that uses OpenAI's language models. It's set up as a testing environment for exploring LangGraph features and patterns.

## Prerequisites

- Python 3.11+
- OpenAI API key

## Setup

1. Install dependencies using `uv`:
   ```bash
   uv sync
   ```

2. Create a `.env` file with your OpenAI API key:
   ```bash
   cp .env.example .env
   ```

3. Edit `.env` and add your OpenAI API key:
   ```
   OPENAI_API_KEY=sk-your-actual-key-here
   ```

## Running the Example

```bash
uv run main.py
```

## Project Structure

- `main.py` - Simple LangGraph example with OpenAI integration
- `.env.example` - Template for environment variables
- `pyproject.toml` - Project dependencies managed by uv

## Dependencies

- **langgraph** - Framework for building stateful, multi-actor applications with LLMs
- **langchain** - Building applications with LLMs
- **langchain-openai** - OpenAI integration for LangChain
- **openai** - Official OpenAI Python client
- **python-dotenv** - Environment variable management

## Next Steps

- Explore more complex LangGraph patterns (agents, tools, checkpointing)
- Add custom nodes and edges to the workflow
- Implement multi-agent systems
- Test different OpenAI models and parameters
