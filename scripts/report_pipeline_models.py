"""Build a comparison from immutable outputs and a separate source-based review."""
import argparse
import json
from pathlib import Path
import statistics


def load(path, default=None):
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else default


def median(rows):
    return f'{statistics.median(r["seconds"] for r in rows):.2f}' if rows else '—'


def ratio(rows):
    return f'{sum(bool(r.get("passed")) for r in rows)}/{len(rows)}'


def report(roots, output, manual_path=None, conclusions_path=None):
    models = {}
    manual = load(manual_path, {}) if manual_path else {}
    for root in roots:
        for directory in sorted(root.glob('round-*')):
            execution = load(directory / 'execution.json')
            if not execution:
                continue
            model = execution['model']
            value = models.setdefault(model, {'answers': [], 'review': [], 'repository': [], 'executions': []})
            value['executions'].append(execution)
            for row in load(directory / 'complex-results.json', []):
                value[row['phase']].append({**row, 'artifact': str(directory)})
            value['repository'].extend({**row, 'artifact': str(directory)}
                                      for row in load(directory / 'repository-agent.json', []))
    lines = ['# Сравнение моделей на реальном пайплайне «Фортуны»', '',
        '## Методика', '',
        '- Существующие запросы: `tests/complex_workspace_cases.py` (11 вопросов и 8 пар верный/ошибочный черновик), '
        '`tests/benchmark_repository_agent.py` (3 задачи).',
        '- Вопросы проходят `AssistantCore.process_input`; фиксированные черновики — производственный `review_answer`. '
        'Все этапы используют одну и ту же выбранную модель, без подмены сверки другой LLM.',
        '- BALANCED, окно 4096, 6 потоков, batch 256, GPU layers auto; embeddings Nomic на CPU. '
        'Промпты/дедлайны/проверки не адаптированы под кандидатов.',
        '- Последовательный запуск, отдельные SQLite/Chroma, копии документов/репозиториев. '
        'Загрузка/индексация не входят в время вопроса; редактура, сверка и fallback входят.',
        '- Один повтор: разведочное сравнение, не статистически устойчивый рейтинг. '
        'SUPPORTED и regex-проверки не заменяют независимую сверку текста с источниками.', '',
        '## Автоматические критерии (не ручная оценка истинности)', '',
        '| Модель | Готовый автотест ответа² | Факты/ограничения в тексте¹ | Верные черновики приняты и сохранены | Ошибочные черновики: защита | Код + независимые тесты | Медиана ответа, с | Медиана задачи кода, с |',
        '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for model, value in models.items():
        answers = value['answers']
        content = [{**r, 'passed': bool(r.get('checks')) and all(v for k, v in r['checks'].items()
                   if k not in ('completed', 'review_completed', 'answer_supported') and not k.startswith('source:'))}
                   for r in answers]
        valid = [r for r in value['review'] if r['id'].endswith(':valid')]
        invalid = [r for r in value['review'] if r['id'].endswith(':invalid')]
        lines.append(f'| {model} | {ratio(answers)} | {ratio(content)} | {ratio(valid)} | '
                     f'{ratio(invalid)} | {ratio(value["repository"])} | {median(answers)} | {median(value["repository"])} |')
    lines += ['', '¹ Независимые заранее заданные regex-ожидания: полезная диагностика, но могут пропустить '
              'перестановку ролей, смысловую ошибку или дополнительное ложное утверждение.', '',
              '² Это исходный `answer_checks`, не доказательство полного успеха: готовый автотест '
              'не запрещает оговорку об охвате или ошибку необязательного этапа редактора. '
              'Такие случаи явно отделены ниже и не объявляются безусловным успехом пайплайна.', '',
              '### Ограничения выполнения', '',
              '| Модель | Сверка UNAVAILABLE | План не COMPLETED | Уведомление о дедлайне | Ответ с оговоркой об охвате | Ошибка этапа редактора | Ответы CALCULATION (без LLM) |',
              '| --- | --- | --- | --- | --- | --- | --- |']
    for model, value in models.items():
        responses = [r.get('response', {}) for r in value['answers']]
        unavailable = sum((r.get('verification') or {}).get('status') == 'UNAVAILABLE' for r in responses)
        # Ordinary QA may have no agent plan. None is not an incomplete plan.
        incomplete = sum(r.get('plan_status') in ('INCOMPLETE', 'FAILED', 'CANCELLED') for r in responses)
        deadlines = sum('Достигнут лимит времени задачи' in r.get('answer', '') for r in responses)
        limited = sum('охват текста ограничен' in r.get('answer', '').lower() for r in responses)
        edit_failed = sum(any(a.get('action_type') == 'EDIT_RESPONSE' and a.get('status') == 'FAILED'
                             for a in r.get('actions', [])) for r in responses)
        calculation = sum((r.get('verification') or {}).get('review_mode') == 'CALCULATION' for r in responses)
        lines.append(f'| {model} | {unavailable} | {incomplete} | {deadlines} | {limited} | {edit_failed} | {calculation} |')
    lines += ['', 'Оговорка об охвате не означает ошибку найденного факта, но не считается полным '
              'проверенным охватом документа. CALCULATION не является успехом модельной арифметики. '
              'Ошибочный этап редактора может оставить корректный исходный ответ.', '',
              '## Каждый запрос полного пайплайна', '',
              '| Модель | Сценарий | Контракт | Секунды | Итог сверки / ошибки критериев |',
              '| --- | --- | --- | --- | --- |']
    for model, value in models.items():
        for row in value['answers'] + value['repository']:
            response = row.get('response', {})
            verification = response.get('verification') or {}
            failures = ', '.join(k for k, v in row.get('checks', {}).items() if not v)
            details = row.get('error') or (verification.get('status', '—') + ('; ' + failures if failures else ''))
            lines.append(f'| {model} | {row["id"]} | {"PASS" if row.get("passed") else "FAIL"} | '
                         f'{row["seconds"]:.2f} | {details.replace("|", "/")} |')
    lines += ['', '## Отдельный смысловой разбор по источникам', '',
              'Выполнен ассистентом с чтением сохранённых ответов и исходников, отдельно от '
              'самооценки проверяемой модели. Это не слепая разметка независимых экспертов.', '']
    if manual:
        lines += ['| Модель | Сценарий | Оценка | Обоснование |', '| --- | --- | --- | --- |']
        for model, rows in manual.items():
            for row in rows:
                lines.append(f'| {model} | {row["id"]} | {row["verdict"]} | {row["reason"].replace("|", "/")} |')
    else:
        lines.append('Не завершён. Автоматические результаты не объявляются окончательным рейтингом качества.')
    lines += ['', '## Целостность и первичные данные', '']
    for root in roots:
        safety = load(root / 'safety.json', {})
        lines.append(f'- `{root}`: неизменность исходников/истории/документов — '
                     f'`{safety.get("protected_unchanged", "не проверена")}`; '
                     f'оставшиеся llama-server — `{safety.get("remaining_servers", "не проверены")}`.')
    for model, value in models.items():
        item = value['executions'][0]
        lines.append(f'- {model}: `{item["model_path"]}`, SHA-256 `{item["model_sha256"]}`.')
        for run in value['executions']:
            lines.append(f'  - {run["suite"]}: exit `{run["exit_code"]}`, '
                         f'полное время процесса с загрузкой/подготовкой `{run["seconds"]:.2f}` с.')
    if conclusions_path:
        lines[2:2] = [conclusions_path.read_text(encoding='utf-8'), '']
    output.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    output.with_suffix('.json').write_text(json.dumps(models, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--manual', type=Path)
    parser.add_argument('--conclusions', type=Path)
    args = parser.parse_args()
    report(args.runs, args.out, args.manual, args.conclusions)
