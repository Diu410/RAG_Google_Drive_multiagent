"""Keep review metadata separate from the published answer text."""
from copy import deepcopy
from pydantic_models import VerificationResult


def publish_reviewed_answer(answer, verification):
    if isinstance(verification, dict):verification = VerificationResult.model_validate(verification)
    # Never silently reuse an assessment for different prose.
    if verification.checked_answer != answer:
        return answer, VerificationResult(status='UNAVAILABLE',checked_answer=answer,
            review_mode=verification.review_mode,warning='Сохранённая оценка относится к другому тексту.')
    return answer, verification


def preserve_answer(execution, question, data, *, contextual):
    """Request-local checkpoint of completed prose, not a streamed partial draft."""
    if question != getattr(getattr(execution, 'task', None), 'user_input', None):
        execution.answer_checkpoint = None
        return
    if (data.get('strategy') not in {'WORKSPACE_QA', 'DOCUMENT_QA', 'GRAPH_QUERY', 'DEEP_ANALYSIS'}
            or not data.get('results') or not str(data.get('final', '')).strip()):
        execution.answer_checkpoint = None
        return
    execution.answer_checkpoint = {'data': deepcopy(data), 'contextual': contextual}


def timed_out_answer(execution):
    """Keep exact completed versions/assessments, never certify unfinished work."""
    saved = getattr(execution, 'answer_checkpoint', None)
    if not saved:
        return None
    from llm_contract import GenerationDeadlineExceeded
    from verifier import unavailable_result, checked_sentences_after_timeout
    data = deepcopy(saved['data'])
    answer = data['final']
    verification = data.get('verification')
    if isinstance(verification, dict):
        verification = VerificationResult.model_validate(verification)
    if verification is None or verification.checked_answer != answer:
        verification = unavailable_result(GenerationDeadlineExceeded()).model_copy(update={
            'checked_answer': answer, 'review_mode': 'CONTEXTUAL' if saved['contextual'] else 'STRICT'})
    if not saved['contextual']:
        selected = checked_sentences_after_timeout(answer, data['results'], verification)
        if selected:
            answer, verification = selected
        else:
            # Strict callers retain their publication policy. Unchecked facts
            # remain in the draft, not the main answer.
            answer = 'Черновик сохранён, но проверка ответа не завершена.'
            previous = verification.model_dump(mode='json')
            verification = unavailable_result(GenerationDeadlineExceeded()).model_copy(update={
                'review_mode': 'STRICT', 'review_details': {'draft_verification': previous}})
    notice = ('Достигнут лимит времени задачи. Ответ сохранён, но сверка не завершена; '
              'непроверенные утверждения не подтверждены.' if verification.status == 'UNAVAILABLE' else
              'Достигнут лимит времени задачи. Сохранены ответ и завершённые оценки сверки.')
    answer = answer.rstrip() + '\n\n' + notice
    verification = verification.model_copy(update={'checked_answer': answer,
        'warning': ' '.join(dict.fromkeys(filter(None, [verification.warning, notice]))),
        'review_details': {**(verification.review_details or {}), 'task_timeout': True}})
    data.update(final=answer, verification=verification, plan_status='INCOMPLETE')
    return data
