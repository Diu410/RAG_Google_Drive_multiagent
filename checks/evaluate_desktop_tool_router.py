"""Replay varied requests against a running local llama-server without executing effects."""
import argparse
from pathlib import Path
import sys
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'api'))
from desktop_tool_router import choose_tool, offered_tools
from llama_provider import LlamaCppProvider


CASES = [
    ('найди в интернете, что значит верити', 'web', 'верити'),
    ('Поищи онлайн, что означает слово «верити»', 'web', 'верити'),
    ('Посмотри в интернете, почему так назвали книгу Верити', 'web', 'Верити'),
    ('В вебе найди значение слова verity', 'web', 'verity'),
    ('Открой браузер', 'default_browser', ''),
    ('Мне бы зайти в браузер', 'default_browser', ''),
    ('Браузер бы запустить', 'default_browser', ''),
    ('Открой Blender', 'installed_app', 'Blender'),
    ('Блендер запустить как программу', 'installed_app', 'Блендер'),
    ('Можно открыть программу Blender?', 'installed_app', 'Blender'),
    ('Хочу посмотреть, чем забита оперативная память', 'diagnose', ''),
    ('Как узнать, кто сейчас грузит процессор?', 'diagnose', ''),
    ('По ощущениям ПК лагает, глянь нагрузку', 'diagnose', ''),
    ('Сколько там свободного на диске осталось?', 'system', ''),
    ('Есть ли сейчас запущенные процессы Python?', 'processes', 'Python'),
    ('Какие приложения у меня вообще стоят?', 'apps', ''),
    ('Какие окна на рабочем столе сейчас открыты?', 'windows', ''),
    ('Проверь, не появился ли ещё один PDF', 'pdf_status', ''),
    ('Среди файлов этой папки PDF новый появился?', 'pdf_status', ''),
    ('Можешь глянуть, какие файлы в папке одинаковые по содержимому?', 'duplicates', ''),
    ('Хочу увидеть размер файла notes.md', 'stat', 'notes.md'),
    ('Переключи меня на окно «Заметки»', 'focus', 'Заметки'),
    ('Будет новый PDF, дай знать', 'watch_pdf', ''),
    ('Прогони проектные тесты, пожалуйста', 'run', 'tests'),
    ('Можешь собрать проект в фоне?', 'background_build', ''),
    ('Покажи, как закончилась фоновая сборка, нужен её вывод', 'job_log', ''),
    ('Как самому открыть браузер?', None, ''),
    ('Не открывай браузер', None, ''),
    ('Если я скажу «открой Blender», что произойдёт?', None, ''),
    ('В тексте написано: «Запусти сборку в фоне»', None, ''),
    ('О чём говорится в PDF отчёте?', None, ''),
    ('Сравни по тексту нагрузку в двух отчётах', None, ''),
    ('У меня новая глава в PDF о том, как запускать программы', None, ''),
]
VARIANTS = [
    ('Мне бы посмотреть в сети, что понимают под словом Verity', 'web', 'Verity'),
    ('Пожалуйста, найди онлайн происхождение термина верити', 'web', 'верити'),
    ('Браузер по умолчанию можешь запустить?', 'default_browser', ''),
    ('Can you open the default browser?', 'default_browser', ''),
    ('Блендер запусти, пожалуйста', 'installed_app', 'Блендер'),
    ('Программу Blender можно открыть?', 'installed_app', 'Blender'),
    ('Что у нас кушает оперативную память прямо сейчас?', 'diagnose', ''),
    ('Можешь перечислить открытые окна?', 'windows', ''),
    ('Глянь, свежий PDF уже есть в текущей папке?', 'pdf_status', ''),
    ('Пожалуйста, принеси на передний план окно Блокнот', 'focus', 'Блокнот'),
    ('После появления PDF в папке дай знать', 'watch_pdf', ''),
    ('Повтори фразу «Открой браузер», это пример', None, ''),
    ('Как самостоятельно запустить тесты проекта?', None, ''),
    ('Не запускай браузер, просто объясни меню', None, ''),
    ('Что написано в новом PDF?', None, ''),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--server', default='http://127.0.0.1:8081')
    parser.add_argument('--variants', action='store_true')
    args = parser.parse_args()
    if urlsplit(args.server).hostname not in {'localhost', '127.0.0.1', '::1'}:
        parser.error('Use a local inference server')
    provider = LlamaCppProvider(args.server)
    passed = 0
    try:
        cases = CASES + VARIANTS if args.variants else CASES
        for question, expected, argument in cases:
            options = offered_tools(question, True, after_file_miss=question == 'Открой Blender')
            choice = choose_tool(question, options, 'BALANCED', provider=provider) if options else None
            actual_argument = choice[1].casefold() if choice else ''
            ok = (choice[0] if choice else None) == expected and (
                not argument or (argument.casefold() in actual_argument if expected == 'web'
                                 else argument.casefold() == actual_argument))
            print('PASS' if ok else 'FAIL', expected, repr(question), '=>', choice, flush=True)
            passed += ok
    finally:
        provider.close()
    print(f'{passed}/{len(cases)}')
    return passed != len(cases)


if __name__ == '__main__':
    raise SystemExit(main())
