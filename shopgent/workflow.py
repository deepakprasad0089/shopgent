"""LangGraph assembly and explicit stage-by-stage runner."""
from typing import Any, Dict, Optional
from langgraph.graph import END, START, StateGraph
from .nodes import (build_llm, build_tavily, build_youtube_client, tavily_search_node_factory, schema_mapping_node_factory, product_comparison_node_factory, youtube_review_node_factory, display_node, send_email_node_factory, _invoke_traced_stage)
from .schemas import State

def build_graph():
    llm = build_llm()
    tavily_client = build_tavily()
    youtube_client = build_youtube_client()
    builder = StateGraph(State)
    builder.add_node("tavily_search", tavily_search_node_factory(tavily_client))
    builder.add_node("schema_mapping", schema_mapping_node_factory(llm, tavily_client))
    builder.add_node("product_comparison", product_comparison_node_factory(llm))
    builder.add_node("youtube_review", youtube_review_node_factory(youtube_client))
    builder.add_node("display", display_node)
    builder.add_node("send_email", send_email_node_factory(llm))
    builder.add_edge(START, "tavily_search")
    builder.add_edge("tavily_search", "schema_mapping")
    builder.add_edge("schema_mapping", "product_comparison")
    builder.add_edge("product_comparison", "youtube_review")
    builder.add_edge("youtube_review", "display")
    builder.add_edge("display", END)
    builder.add_edge("youtube_review", "send_email")
    builder.add_edge("send_email", END)
    return builder.compile()

def run_shopgent(query: str, email: Optional[str] = None) -> Dict[str, Any]:
    state: State = {"query": query}
    if email:
        state["email"] = email
    return build_graph().invoke(state)

def iter_staged(query: str, email: Optional[str] = None):
    """Yield stage events as nodes run, followed by the completed result."""
    llm = build_llm()
    tavily_client = build_tavily()
    youtube_client = build_youtube_client()
    state: State = {"query": query}
    if email:
        state["email"] = email
    stages = [
        ("search", "Searching the web", tavily_search_node_factory(tavily_client)),
        ("extract", "Reading reviews and extracting products", schema_mapping_node_factory(llm, tavily_client)),
        ("compare", "Comparing products", product_comparison_node_factory(llm)),
        ("youtube", "Finding a YouTube review", youtube_review_node_factory(youtube_client)),
        ("recommendation", "Preparing your recommendation", display_node),
    ]
    if email:
        stages.append(("email", "Sending your email recommendation", send_email_node_factory(llm)))
    for stage_id, label, node in stages:
        yield {"type": "stage", "stage": stage_id, "label": label, "status": "running"}
        stage_messages = {
            "search": "Searching marketplaces, independent review sites, Reddit, and YouTube.",
            "extract": "Extracting products and checking exact Amazon.in and Flipkart listings.",
            "compare": "Comparing the products using the review evidence.",
            "youtube": "Checking YouTube for a product review.",
            "recommendation": "Preparing the shortlist and recommendation.",
            "email": "Preparing and sending the email recommendation.",
        }
        if stage_id in stage_messages:
            yield {"type": "activity", "stage": stage_id, "message": stage_messages[stage_id]}
        updates = (node(state) if stage_id == "email" else _invoke_traced_stage(stage_id, node, state)) or {}
        activities = updates.pop("_activities", [])
        state.update(updates)
        for activity in activities:
            yield {"type": "activity", "stage": stage_id, **activity}
        if stage_id == "extract":
            count = len(state.get("product_schema") or [])
            yield {"type": "activity", "stage": stage_id, "message": f"Extracted {count} product(s) from the review pages."}
        elif stage_id == "compare":
            count = len(state.get("comparison") or [])
            yield {"type": "activity", "stage": stage_id, "message": f"Prepared comparisons for {count} product(s)." if count else "Not enough product details were available to compare options."}
        elif stage_id == "youtube":
            link = state.get("youtube_link")
            yield {"type": "activity", "stage": stage_id, "message": "Found a YouTube review." if link else "No YouTube review was found; continuing without one.", **({"source_url": link, "source_title": "Open YouTube review", "source_domain": "youtube.com"} if link else {})}
        state.pop("_activities", None)
        yield {"type": "stage", "stage": stage_id, "label": label, "status": "complete"}
    yield {"type": "result", "result": state}
