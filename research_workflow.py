
import os
import json
from typing import TypedDict, List, Dict, Any

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from ddgs import DDGS


# ----------------------------------
# LLM CONFIGURATION
# ----------------------------------

def get_llm():
    return ChatOpenAI(
        model="openrouter/free",
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",
        temperature=0.2,
        max_tokens=2000
    )


# ----------------------------------
# WEB SEARCH TOOL
# ----------------------------------

def search_web(query, max_results=4):

    results = []

    with DDGS() as ddgs:
        items = ddgs.text(query, max_results=max_results)

        for item in items:
            results.append({
                "title": item.get("title", ""),
                "url": item.get("href", ""),
                "snippet": item.get("body", "")
            })

    return results


# ----------------------------------
# SHARED STATE
# ----------------------------------

class ResearchState(TypedDict, total=False):

    topic: str
    plan: str
    queries: List[str]
    research: List[Dict[str, Any]]
    fact_check: str
    report: str


# ----------------------------------
# AGENT 1: SUPERVISOR
# ----------------------------------

def supervisor_agent(state: ResearchState):

    print("\n[SUPERVISOR] Creating research plan...")

    llm = get_llm()

    response = llm.invoke([
        SystemMessage(
            content="You are an expert research supervisor. "
                    "Create focused, evidence-based research plans."
        ),
        HumanMessage(
            content=f"""
            Research topic: {state['topic']}

            Create a research plan containing:
            1. Main research objective
            2. Four important sub-questions
            3. Types of evidence needed

            Be clear and concise.
            """
        )
    ])

    return {"plan": response.content}


# ----------------------------------
# AGENT 2: RESEARCHER
# ----------------------------------

def researcher_agent(state: ResearchState):

    print("\n[RESEARCHER] Collecting web evidence...")

    llm = get_llm()

    response = llm.invoke([
        HumanMessage(
            content=f"""
            Based on this research topic and plan, generate
            exactly four different web search queries.

            Topic: {state['topic']}
            Plan: {state['plan']}

            Return only one query per line.
            Do not number the queries.
            """
        )
    ])

    queries = [
        line.strip().lstrip("0123456789.-) ")
        for line in response.content.splitlines()
        if line.strip()
    ]

    queries = queries[:4]

    if not queries:
        queries = [state["topic"]]

    all_results = []
    seen_urls = set()

    for query in queries:

        try:
            results = search_web(query)

            for result in results:

                url = result.get("url", "")

                if url and url not in seen_urls:
                    seen_urls.add(url)

                    all_results.append({
                        "query": query,
                        **result
                    })

        except Exception as error:
            print("Search error:", error)

    print("Sources collected:", len(all_results))

    return {
        "queries": queries,
        "research": all_results
    }


# ----------------------------------
# AGENT 3: FACT CHECKER
# ----------------------------------

def fact_checker_agent(state: ResearchState):

    print("\n[FACT CHECKER] Verifying claims...")

    llm = get_llm()

    evidence = json.dumps(
        state.get("research", []),
        indent=2,
        ensure_ascii=False
    )

    response = llm.invoke([
        SystemMessage(
            content="You are a careful and skeptical fact checker. "
                    "Never claim that a source proves something unless "
                    "its supplied evidence supports the claim."
        ),
        HumanMessage(
            content=f"""
            Topic: {state['topic']}

            Research evidence:
            {evidence}

            Review important factual claims.

            Label each claim:
            SUPPORTED
            PARTIALLY SUPPORTED
            UNSUPPORTED

            Explain your reasoning and identify source URLs.

            Also identify:
            - Conflicting evidence
            - Missing information
            - Claims requiring further verification

            Do not invent evidence.
            """
        )
    ])

    return {"fact_check": response.content}


# ----------------------------------
# AGENT 4: WRITER
# ----------------------------------

def writer_agent(state: ResearchState):

    print("\n[WRITER] Preparing research report...")

    llm = get_llm()

    evidence = json.dumps(
        state.get("research", []),
        indent=2,
        ensure_ascii=False
    )

    response = llm.invoke([
        SystemMessage(
            content="You are a professional research report writer. "
                    "Write clear, structured, evidence-based reports."
        ),
        HumanMessage(
            content=f"""
            Write a research report in Markdown.

            Topic: {state['topic']}

            Research plan:
            {state['plan']}

            Collected evidence:
            {evidence}

            Fact-check results:
            {state['fact_check']}

            Use this structure:

            # Research Report

            ## 1. Executive Summary

            ## 2. Research Objective

            ## 3. Research Methodology

            ## 4. Key Findings

            ## 5. Fact-Check Results

            ## 6. Limitations

            ## 7. Conclusion

            ## 8. References

            Cite sources inline using [S1], [S2], etc.
            Match these IDs to the exact source URLs in
            the collected evidence.

            Never invent sources, URLs, or findings.
            Clearly identify unsupported claims.
            """
        )
    ])

    return {"report": response.content}


# ----------------------------------
# LANGGRAPH WORKFLOW
# ----------------------------------

def build_graph():

    workflow = StateGraph(ResearchState)

    workflow.add_node("supervisor", supervisor_agent)
    workflow.add_node("researcher", researcher_agent)
    workflow.add_node("fact_checker", fact_checker_agent)
    workflow.add_node("writer", writer_agent)

    workflow.add_edge(START, "supervisor")
    workflow.add_edge("supervisor", "researcher")
    workflow.add_edge("researcher", "fact_checker")
    workflow.add_edge("fact_checker", "writer")
    workflow.add_edge("writer", END)

    return workflow.compile()


# ----------------------------------
# RUN COMPLETE WORKFLOW
# ----------------------------------

def run_research(topic: str):

    if not topic or not topic.strip():
        raise ValueError("Please provide a research topic.")

    app = build_graph()

    result = app.invoke({
        "topic": topic.strip()
    })

    return result


def create_research_plan(topic: str):

    result = supervisor_agent({
        "topic": topic
    })

    return result["plan"]
