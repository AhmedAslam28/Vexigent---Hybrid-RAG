"""
llm_service.py — Query engines on top of the LLM gateway.

Exports
-------
hybrid_rag_query()      Single-shot pipeline: hybrid retrieval → domain prompt → LLM.
run_langchain_agent()   LangChain ReAct agent whose tools are bound to one tenant.

Every LLM call goes through llm_gateway; provider failures raise LLMError and
are surfaced to the API as HTTP errors — never as answer text.
"""

import logging
from typing import Any, Dict, List, Optional

from langchain.agents import AgentExecutor, create_react_agent
from langchain.agents.agent import RunnableAgent
from langchain_core.prompts import PromptTemplate as CorePromptTemplate

from config import get_domain_system_prompt
from llm_gateway import LLMError, complete, get_chat_model, resolve_model

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# HYBRID PROMPT + RAG QUERY ENGINE
# ─────────────────────────────────────────────────────────────────────────────

def hybrid_rag_query(
    query: str,
    tenant_id: str,
    model_name: Optional[str],
    domain: str,
    session_id: str = None,
    top_k: int = 8,
    use_reranker: Optional[bool] = None,
    use_query_rewriter: bool = False,
    content_types: List[str] = None,
    enhanced_logger=None,
) -> Dict[str, Any]:
    """
    Hybrid Prompt + RAG pipeline:
      1. Tenant-scoped hybrid retrieval (dense + BM25, RRF, optional rerank)
      2. Domain-aware system prompt injection
      3. Composed prompt → LLM call through the gateway
      4. Return answer + explanation

    Raises LLMError if the provider call fails.
    """
    from rag_service import _format_docs_for_prompt, retrieve

    model = resolve_model(model_name)
    retrieved_docs = retrieve(
        query=query,
        tenant_id=tenant_id,
        content_types=content_types,
        top_k=top_k,
        use_reranker=use_reranker,
        use_query_rewriter=use_query_rewriter,
    )

    system_prompt = get_domain_system_prompt(domain)
    context_text  = _format_docs_for_prompt(retrieved_docs)

    if retrieved_docs:
        user_prompt = (
            f"=== RETRIEVED DOCUMENT CONTEXT ===\n{context_text}\n"
            f"===================================\n\n"
            f"Question: {query}\n\n"
            f"Answer based strictly on the context above. "
            f"If the context does not contain a complete answer, say so and provide "
            f"whatever partial information is available."
        )
    else:
        user_prompt = (
            f"No matching documents were found in your uploads.\n\n"
            f"Question: {query}\n\n"
            f"Please advise the user to upload relevant documents first, or answer "
            f"from your general knowledge if appropriate, clearly saying so."
        )

    answer = complete(user_prompt, model=model, system=system_prompt)

    explanation = (
        f"Model: {model}\n"
        f"Domain: {domain}\n"
        f"Retrieved {len(retrieved_docs)} chunks (hybrid: dense + BM25, RRF) | "
        f"Top-K: {top_k} | Reranker: {use_reranker} | Query rewriter: {use_query_rewriter}\n\n"
        f"Chunks used:\n"
    )
    for i, doc in enumerate(retrieved_docs):
        fname = doc.metadata.get("filename", "?")
        ct    = doc.metadata.get("content_type", "")
        via   = "+".join(sorted(doc.metadata.get("retrievers", {}))) or "-"
        explanation += f"\n[{i+1}] {fname} ({ct}, via {via})\n{doc.page_content[:300].strip()}\n{'-'*40}\n"

    if enhanced_logger:
        enhanced_logger.log_query(tenant_id, session_id, query, model, len(retrieved_docs))

    return {"answer": answer, "explanation": explanation, "success": True}


# ─────────────────────────────────────────────────────────────────────────────
# REACT PROMPT TEMPLATE
# ─────────────────────────────────────────────────────────────────────────────

REACT_TEMPLATE = """{system_prompt}

You have access to the following tools:

{tools}

TOOL SELECTION RULES — follow these exactly:
- "what do you see in the image" / "describe the image/photo/picture" / "who is in the image"
  → use search_images
- "what was said" / "summarize the speech" / "what happened at X seconds" / "first/last sentence"
  → use search_audio
- "what happens in the video" / "describe the video" / "what did they say in the video"
  → use search_video
- "summarize the PDF" / "what does the document say" / "find in the report"
  → use search_documents
- "how many images/files/documents" / "what have I uploaded" / "list my files"
  → use count_and_list_files
- "what content types are available" / "what is indexed"
  → use list_indexed_content

Use the following format EXACTLY:

Question: the input question you must answer
Thought: which tool should I use based on the question type?
Action: the action to take, must be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
Thought: I now have enough information to answer
Final Answer: [write your complete answer here]

CRITICAL: After receiving an Observation, go directly to Final Answer if you have enough information.
Do NOT call the same tool twice. Do NOT end on Thought alone — always follow with Action or Final Answer.

Begin!

Question: {input}
Thought:{agent_scratchpad}"""


# ─────────────────────────────────────────────────────────────────────────────
# LANGCHAIN REACT AGENT
# ─────────────────────────────────────────────────────────────────────────────

def _handle_parse_error(error) -> str:
    err_str = str(error)
    if "Final Answer:" in err_str:
        return err_str.split("Final Answer:")[-1].strip()
    if "Invalid Format:" in err_str:
        text = err_str.replace("Invalid Format: Missing 'Action:' after 'Thought:'", "").strip()
        if len(text) > 20:
            return text
    return "I encountered a formatting issue. Please try rephrasing your question."


def run_langchain_agent(
    query: str,
    tenant_id: str,
    model_name: Optional[str],
    domain: str,
    session_id: str = None,
    top_k: int = 8,
    use_reranker: Optional[bool] = None,
    use_query_rewriter: bool = False,
    content_types: List[str] = None,
    max_iterations: int = 8,
    enhanced_logger=None,
) -> Dict[str, Any]:
    """
    LangChain AgentExecutor with a genuine ReAct loop. The chat model is
    ChatLiteLLM (same gateway, same key); the tools are bound to `tenant_id`.
    Falls back to hybrid_rag_query (same tenant) if the agent itself breaks;
    provider errors are not retried and propagate as LLMError.
    """
    from rag_service import build_agent_tools

    model = resolve_model(model_name)
    tools = build_agent_tools(
        tenant_id=tenant_id,
        content_types=content_types or ["text", "image", "audio", "video"],
        top_k=top_k,
        use_reranker=use_reranker,
        use_query_rewriter=use_query_rewriter,
    )

    try:
        prompt = CorePromptTemplate.from_template(
            REACT_TEMPLATE.replace("{system_prompt}", get_domain_system_prompt(domain))
        )
        react = create_react_agent(llm=get_chat_model(model), tools=tools, prompt=prompt)
        # Non-streaming: one plain completion per step through the gateway.
        agent = RunnableAgent(runnable=react, input_keys_arg=["input"],
                              return_keys_arg=["output"], stream_runnable=False)
        executor = AgentExecutor(
            agent=agent,
            tools=tools,
            verbose=False,
            max_iterations=max_iterations,
            max_execution_time=60,
            handle_parsing_errors=_handle_parse_error,
            return_intermediate_steps=True,
        )
        result = executor.invoke({"input": query})
    except Exception as e:
        if _is_provider_error(e):
            raise LLMError(f"{type(e).__name__}: {e}") from e
        logger.error(f"❌ LangChain agent error: {e} — falling back to hybrid_rag_query")
        return hybrid_rag_query(
            query=query, tenant_id=tenant_id, model_name=model, domain=domain,
            session_id=session_id, top_k=top_k, use_reranker=use_reranker,
            use_query_rewriter=use_query_rewriter, content_types=content_types,
            enhanced_logger=enhanced_logger,
        )

    answer = result.get("output") or "No answer produced."
    steps  = result.get("intermediate_steps", [])

    explanation = (
        f"Model: {model}\n"
        f"Domain: {domain} | Agent: LangChain ReAct\n"
        f"Iterations: {len(steps)} | Top-K: {top_k} | "
        f"Reranker: {use_reranker} | Query rewriter: {use_query_rewriter}\n\n"
        f"Agent reasoning trace:\n"
    )
    for i, (action, observation) in enumerate(steps, 1):
        explanation += (
            f"\n── Step {i} ──────────────────────────\n"
            f"Tool called : {action.tool}\n"
            f"Tool input  : {action.tool_input}\n"
            f"Observation : {str(observation)[:400]}\n"
        )

    if enhanced_logger:
        enhanced_logger.log_query(tenant_id, session_id, query, f"agent/{model}", len(steps))

    return {"answer": answer, "explanation": explanation, "success": True}


def _is_provider_error(e: Exception) -> bool:
    """LiteLLM raises subclasses of openai.APIError for provider failures."""
    if isinstance(e, LLMError):
        return True
    try:
        import litellm
        return isinstance(e, (litellm.exceptions.APIError, litellm.exceptions.AuthenticationError,
                              litellm.exceptions.RateLimitError, litellm.exceptions.Timeout,
                              litellm.exceptions.APIConnectionError, litellm.exceptions.BadRequestError,
                              litellm.exceptions.NotFoundError, litellm.exceptions.ServiceUnavailableError))
    except Exception:
        return False
