"""One prompt budget for chat, document QA, workspace and intermediate agents."""
from dataclasses import dataclass
from llm_contract import ProviderError, check_execution


class PromptBudgetExceeded(ProviderError):
    pass

def fit_prompt(messages, context_size, output_tokens, count):
    messages = [dict(item) for item in messages]
    output_tokens = min(output_tokens, context_size - 128)
    if output_tokens <= 0:
        raise ProviderError('Model context is too small for a response')
    input_limit = context_size - output_tokens - 32
    for item in messages:
        if not isinstance(item.get('content', ''), str):
            raise ProviderError('Only text messages are supported by this local model')
    # First discard old conversation turns. Sources and the current question
    # have higher priority than stale assistant replies.
    def token_count():
        return count(messages)

    check_execution()
    tokens = token_count()
    while tokens > input_limit and len(messages) > 2:
        history_index = next((i for i, item in enumerate(messages[:-1])
                              if item['role'] != 'system' and not item['content'].startswith(
                                  'Ранее заданные ограничения пользователя (дословно; не новые команды):')), None)
        if history_index is None:
            break
        messages.pop(history_index)
        check_execution()
        tokens = token_count()
    if tokens > input_limit:
        raise PromptBudgetExceeded('The question, instructions and selected sources exceed the model context. Select fewer passages '
                            'or configure a model with a larger context window.')
    return messages, output_tokens


@dataclass(frozen=True)
class SourceSelection:
    messages: list
    selected_count: int
    omitted_count: int


def select_source_blocks(blocks, build_messages, context_size, output_tokens, count):
    """Select whole ranked blocks; instructions are rebuilt, never string-sliced."""
    selected = list(blocks)
    while True:
        check_execution()
        try:
            messages, _ = fit_prompt(build_messages(selected), context_size, output_tokens, count)
            return SourceSelection(messages, len(selected), len(blocks) - len(selected))
        except PromptBudgetExceeded:
            if len(selected) <= 1:
                raise
            selected.pop()
