
# LangGraph Multi-Agent Research Workflow

## Project Overview

An AI-powered research automation system built using
LangGraph and OpenRouter.

## Agents

1. Supervisor Agent
2. Researcher Agent
3. Fact Checker Agent
4. Writer Agent

## Technologies

- Python
- LangGraph
- LangChain
- OpenRouter
- DuckDuckGo
- FastMCP

## Installation

pip install -r requirements.txt

## Configuration

Set your OpenRouter API key:

OPENROUTER_API_KEY=your_api_key

## Run Research

python main.py "Artificial Intelligence in Healthcare"

## Run MCP Server

python mcp_server.py

## MCP Tools

- research_topic
- create_research_plan_tool

## Workflow

Supervisor -> Researcher -> Fact Checker -> Writer
