
from mcp.server.fastmcp import FastMCP

from research_workflow import (
    run_research,
    create_research_plan
)

mcp = FastMCP("Multi-Agent Research Server")


@mcp.tool()
def research_topic(topic: str) -> str:
    """
    Research a topic using four AI agents.

    Agents:
    Supervisor, Researcher, Fact Checker, Writer.

    Returns a complete Markdown research report.
    """

    result = run_research(topic)

    return result["report"]


@mcp.tool()
def create_research_plan_tool(topic: str) -> str:
    """
    Create a research plan using the Supervisor Agent.
    """

    return create_research_plan(topic)


if __name__ == "__main__":

    mcp.run(transport="stdio")
