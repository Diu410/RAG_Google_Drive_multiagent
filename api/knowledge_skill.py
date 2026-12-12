"""Thin adapter around the existing router, RAG, graph and verifier services.

RAG_PIPELINE is deliberately a single high-level action: the existing chain owns
retrieval and generation. No source chunks are copied to the execution journal.
"""
import asyncio
from conversation_context import normalized_history
import logging
import re
from dataclasses import dataclass
from typing import Callable
from assistant_models import AssistantError, ToolResult
from pydantic_models import QueryInput
from query_router import retrieval_plan, QueryStrategy, RouteDecision, route_by_rules


@dataclass
class KnowledgeServices:
    route: Callable
    history: Callable
    general_chat: Callable
    multi_chain: Callable
    rag_chain: Callable
    document_result: Callable
    verify: Callable


_GREETING_RE = re.compile(
    r"^\s*(?:привет(?:ик|ствую)?|здравствуй(?:те)?|добрый\s+(?:день|вечер|утро)|hello|hi|hey)\s*[!.?]*\s*$",
    re.IGNORECASE,
)


def _instant_reply(question: str) -> str | None:
    """Messages requiring no document lookup should never wait for an LLM."""
    from conversation_control import session_announcement_reply
    if announcement := session_announcement_reply(question):
        return announcement
    if not _GREETING_RE.fullmatch(question):
        return None
    if re.search(r"\b(?:hello|hi|hey)\b", question, re.IGNORECASE):
        return "Hello! How can I help?"
    return "Привет! Чем могу помочь?"


class KnowledgeSkill:
    name = 'knowledge'
    description = 'Answer general questions or use the local RAG / GraphRAG pipeline for document requests.'
    input_schema = QueryInput.model_json_schema()
    permissions = ('knowledge:read', 'model:inference')

    def __init__(self, services: KnowledgeServices):
        self.services = services

    async def execute(self, inputs: dict, execution) -> ToolResult:
        query_input = QueryInput.model_validate(inputs)
        local_graph = bool(query_input.workspace_id and inputs.get('_graph_focus'))
        session_id = execution.task.session_id
        model = query_input.model.value
        retrieval_question = inputs.get('_retrieval_question') or query_input.question
        from conversation_context import asks_history_question
        from answer_contract import current_contract
        contract = current_contract.get()
        async with execution.action('ROUTE_QUERY') as action:
            if inputs.get('_graph_focus'):
                route = RouteDecision(strategy=QueryStrategy.GRAPH_QUERY, confidence=1.0)
            elif (contract and contract.source == 'CONVERSATION') or (
                    inputs.get('_history_recall') and asks_history_question(query_input.question)):
                route = RouteDecision(strategy=QueryStrategy.GENERAL_CHAT, confidence=1.0)
            elif contract and contract.source == 'LIBRARY':
                route = route_by_rules(retrieval_question)
                if not route or route.strategy == QueryStrategy.GENERAL_CHAT:
                    route = RouteDecision(strategy=QueryStrategy.DOCUMENT_QA, confidence=1.0)
            else:
                route = await asyncio.to_thread(self.services.route, retrieval_question, model)
            action.output = {'strategy': route.strategy.value}
        plan = retrieval_plan(
            route, query_input.search_mode.value if query_input.search_mode is not None else None
        )
        use_graph = route.strategy in {QueryStrategy.GRAPH_QUERY, QueryStrategy.DEEP_ANALYSIS}
        history = inputs.get('_chat_history')
        if history is None:
            async with execution.action('LOAD_HISTORY'):
                history = await asyncio.to_thread(self.services.history, session_id)
        answer = _instant_reply(query_input.question) if route.strategy == QueryStrategy.GENERAL_CHAT else None
        if route.strategy == QueryStrategy.GENERAL_CHAT and answer is None:
            async with execution.action('GENERATE_RESPONSE'):
                arguments = (query_input.question, history, model, True) if query_input.live_mode else (
                    query_input.question, history, model,
                )
                answer = await asyncio.to_thread(self.services.general_chat, *arguments)
        result = ({"final": answer or "", "context": "", "strategy": route.strategy.value}
                  if route.strategy == QueryStrategy.GENERAL_CHAT else None)
        if result is None:
            from task_policy import ensure_answer_policy
            await ensure_answer_policy(execution, model)
            async with execution.action('RAG_PIPELINE', {'search_mode': plan.mode, 'use_graph': use_graph,
                                                       'automatic_graph': True}) as action:
                focus_arguments = {'graph_focus': inputs['_graph_focus']} if inputs.get('_graph_focus') else {}
                chain = self.services.rag_chain(
                    model=model, search_mode=plan.mode, result_k=plan.result_k,
                    lexical_weight=plan.lexical_weight, query_variants=plan.query_variants,
                    use_graph=use_graph, graph_query=retrieval_question,
                    graph_entities=route.entities, graph_depth=2 if route.strategy == QueryStrategy.DEEP_ANALYSIS else 1,
                    live_mode=query_input.live_mode,
                    **focus_arguments,
                )
                if chain is None:
                    raise AssistantError('RAG unavailable. Check model provider and Chroma.', 503)
                chain_response = await asyncio.to_thread(
                    chain.invoke, {"input": retrieval_question, "chat_history": [m for m in normalized_history(history)
                        if not contract or m['role']=='user']}
                )
                result = {
                    "final": chain_response["answer"],
                    "context": "\n\n".join(d.page_content for d in chain_response.get("context", [])),
                    "results": [self.services.document_result(d) for d in chain_response.get("context", [])],
                    "strategy": route.strategy.value,
                }
                if use_graph:
                    result["graph"] = chain_response.get("graph")
                if local_graph:
                    result['workspace_id'] = query_input.workspace_id
                if not result["results"]:
                    result["final"] = "В локальных документах недостаточно информации для ответа."
                action.output = {'source_count': len(result['results']),
                                 'graph_fast_path': any(source.get('metadata', {}).get('graph_fast_path')
                                                        for source in result['results']),
                                 'graph_source_count': sum('semantic_graph' in source.get('found_by', [])
                                                           for source in result['results'])}
        from answer_publication import preserve_answer, publish_workspace_answer
        from answer_review import contextual_review_enabled
        contextual = contextual_review_enabled()
        draft_answer = result.get('draft', result['final'])
        if result.get('results'):
            preserve_answer(execution, query_input.question, {'draft': draft_answer, **result}, contextual=contextual)
        if query_input.use_multi_agent and not query_input.live_mode and result.get('results'):
            from answer_editing import edit_sourced_answer
            editing_context = '\n\n'.join(
                f"[Источник: {(source.get('metadata') or {}).get('source', source.get('document_id', ''))}; "
                f"chunk: {source.get('chunk_id', '')}]\n{source.get('text', '')}" for source in result['results'])
            revised = await edit_sourced_answer(query_input.question, result['final'], editing_context, model, execution)
            result.update(revised)
            preserve_answer(execution, query_input.question, {'draft': draft_answer, **result}, contextual=contextual)
        verification = None
        if ((not query_input.live_mode or local_graph) and route.strategy != QueryStrategy.GENERAL_CHAT
                and result.get('results')):
            draft = result['final']
            async with execution.action('VERIFY_RESPONSE') as action:
                result["final"], verification = await asyncio.to_thread(
                    self.services.verify,
                    query_input.question,
                    result["final"],
                    result["results"],
                    route.strategy.value,
                    model,
                )
                action.output = {'checked_answer': result['final'],
                    'verification': verification.model_dump(mode='json') if verification else None}
            if result['final'] != draft:
                result.setdefault('draft', draft)
        result["verification"] = verification
        preserve_answer(execution, query_input.question, {'draft': draft_answer, **result}, contextual=contextual)
        return ToolResult(success=True, tool=self.name, summary="Knowledge query completed",
                          data=publish_workspace_answer(result, query_input.question))
