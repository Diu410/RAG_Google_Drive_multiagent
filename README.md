# Фортуна

**Локальный RAG для документов на Windows.** Выберите папку, задайте вопрос обычным языком и откройте фрагменты файлов, на которых основан ответ. Генерация, смысловой поиск и сверка работают на вашем компьютере через `llama-server`.

[Быстрый старт](#быстрый-старт) · [Модели](#локальные-модели) · [Работа с документами](#работа-с-документами) · [Сборка installer](#сборка-installer)

## Быстрый старт

Поддерживаемый сценарий установки из исходников — **Windows 10/11 x64 и PowerShell**. Нужны Git, Python 3.12 x64, Node.js 22 или 24, Rust с MSVC, C++ Build Tools, Windows SDK и WebView2.

<details>
<summary>Установить инструменты на чистой Windows</summary>

```powershell
winget install -e --id Git.Git
winget install -e --id Python.Python.3.12
winget install -e --id OpenJS.NodeJS.LTS
winget install -e --id Rustlang.Rustup
winget install -e --id Microsoft.VisualStudio.2022.BuildTools --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
```

Откройте новое окно PowerShell и выберите MSVC toolchain.

```powershell
rustup default stable-x86_64-pc-windows-msvc
```

Если WebView2 отсутствует, установите Evergreen Runtime. При ручной установке Build Tools выберите **Desktop development with C++** и Windows SDK. [Требования Tauri для Windows](https://v2.tauri.app/start/prerequisites/#windows)

</details>

```powershell
git clone https://github.com/Diu410/RAG_Google_Drive_multiagent.git
cd RAG_Google_Drive_multiagent
npm run setup
npm run desktop:dev
```

`setup` создаёт `.venv`, устанавливает зависимости Python и frontend, подготавливает llama.cpp и скачивает две модели. Модели занимают около **5,4 ГБ**. На первом запуске Tauri компилирует Rust и открывает окно «Фортуны». В следующих сеансах достаточно `npm run desktop:dev`. Backend и серверы моделей запускаются из приложения.

На компьютере с совместимой **NVIDIA** при первой установке можно выбрать CUDA 12.4. По умолчанию устанавливается CPU-сборка. Готовый `runtime/llama` используется при повторном setup. Для смены сборки закройте приложение, переместите этот каталог и запустите setup с нужным вариантом.

```powershell
npm run setup -- -Runtime cuda
npm run desktop:dev
```

## Локальные модели

**Для начала рекомендуем Gemma 4 E4B IT Q4_0 и профиль FAST.** На этой Gemma проверяли ответы по локальным заметкам, в том числе вопросы с несколькими частями и отказ при недостающих сведениях. Время ответа зависит от оборудования, объёма источников и числа проверяемых утверждений.

| Назначение | Модель | Файл в каталоге данных |
| --- | --- | --- |
| Генерация и смысловая сверка | [Gemma 4 E4B IT QAT Q4_0](https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-gguf/blob/4b4a2c1d584be7264f87aac328a1bc739ce81b6c/gemma-4-E4B_q4_0-it.gguf) | `models/gemma-4-E4B_q4_0-it.gguf` |
| Смысловой поиск | [Nomic Embed Text v1.5 F16](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF/blob/0188c9bf409793f810680a5a431e7b899c46104c/nomic-embed-text-v1.5.f16.gguf) | `models/nomic-embed-text.gguf` |

Установка использует фиксированные ревизии и сверяет SHA-256 новых загрузок. После обрыва снова выполните `npm run setup`. Можно воспользоваться собственными весами и сервером. В таком случае установите зависимости командой `npm run setup -- -DependenciesOnly`, положите `llama-server.exe` и DLL одного релиза в `runtime/llama/` и укажите пути к моделям в `.env`. [Совместимая сборка llama.cpp b11060](https://github.com/ggml-org/llama.cpp/releases/tag/b11060) · [Пример настроек](api/.env.example)

Если уже есть Qwen в `models/chat.gguf`, приложение может продолжить работу с ним. В заголовке чата выберите **Gemma 4 · E4B**. Этот выбор сохраняется и действует для FAST, BALANCED и REASONING. После смены embedding-модели перестройте индекс.

## Работа с документами

1. Выберите папку, например Obsidian Vault. В строке **Источники** можно указать всю папку, подпапку или отдельные файлы.
2. Нажмите **Индексировать папку**, чтобы подготовить смысловой поиск. Лексический поиск может найти свежие файлы до обновления векторного индекса.
3. Спросите, например, «Что в заметках сказано о сроках проекта?» Затем уточните «Какие условия там указаны?» Под ответом откройте **Источники** и проверьте нужный фрагмент.
4. Выберите режим ответа в чате. **Строгий** показывает сведения, прошедшие сверку. **С контекстом** при неполном ответе дополнительно показывает относящиеся к вопросу дословные отрывки, отдельно от подтверждённого текста.

Гибридный поиск объединяет совпадения по словам, близость embeddings и доступные связи между документами. Сверка сопоставляет утверждения с исходными цитатами и учитывает область поиска. Пропуски и незавершённая проверка видны в интерфейсе. Черновик и замечания доступны отдельно. Даже при найденной цитате модель может ошибиться в её толковании.

```mermaid
flowchart LR
    Q[Вопрос и область источников] --> R[Гибридный поиск]
    R --> D[Черновик по фрагментам]
    D --> V[Независимая сверка утверждений]
    V --> A[Ответ со ссылками на источники]
```

Также доступны обычный чат, библиотека загруженных документов, поиск файлов по описанию, пересказ папки и экспорт ответа в PDF. Google Drive подключается по желанию для импорта в режиме чтения.

<details>
<summary>Подключить Google Drive</summary>

Включите Google Drive API, создайте OAuth-клиент типа **Desktop app** и положите его JSON в `api/credentials.json`. Из корня проекта запустите авторизацию:

```powershell
.venv\Scripts\python.exe api/gdrive_auth.py
```

После входа появится `api/token.json`. Передайте ссылку на папку Drive через окно документов. Установленное приложение ищет оба файла в своём каталоге данных.

</details>

## Сборка installer

После `npm run setup` выполните:

```powershell
npm run desktop:build
```

NSIS installer появится в `frontend/src-tauri/target/release/bundle/nsis/`. В него входят интерфейс, backend и выбранная сборка llama.cpp. После установки откройте «Фортуну» из меню «Пуск». Для отдельного компьютера скачайте GGUF из таблицы моделей и положите их в `%LOCALAPPDATA%\local.kontur.rag\models\` под указанными именами.

## Настройки и диагностика

| Что искать | Где |
| --- | --- |
| Данные при запуске из исходников | `api/` или каталог, заданный `KONTUR_DATA_DIR` |
| Данные установленной Фортуны | `%LOCALAPPDATA%\local.kontur.rag\` |
| Пути к моделям, ресурсы, адреса серверов | `.env` в каталоге данных. Образец для разработки в `api/.env.example` |
| Журнал запуска desktop | `%LOCALAPPDATA%\local.kontur.rag\backend.log` или переопределённый каталог данных при dev-запуске |
| Журналы моделей | `llama-server.log` и `embedding-server.log` в каталоге данных backend |

Если окно не запустилось, проверьте `backend.log`, Python в `.venv` и C++ Build Tools. Если чат открылся, а модель не загрузилась, проверьте указанный в интерфейсе путь к GGUF, комплект DLL и доступную RAM или VRAM. Чат работает в окне Tauri. Vite используется для desktop-разработки, а API слушает локальное соединение.

## Состав проекта и проверки

| Путь | Назначение |
| --- | --- |
| [api/](api/) | FastAPI, маршрутизация, гибридный поиск, сверка, SQLite и Chroma |
| [frontend/](frontend/) | React, TypeScript, Vite и desktop-оболочка Tauri |
| [scripts/](scripts/) | Установка, диагностика и поддержка локальных моделей |
| [checks/](checks/) | Воспроизводимые проверки сборки и поведения backend |
| [.github/workflows/](.github/workflows/) | CI |

```powershell
.venv\Scripts\python.exe scripts/check_secrets.py
.venv\Scripts\python.exe -m compileall -q api checks scripts frontend/scripts/backend_entry.py
.venv\Scripts\python.exe -m unittest discover -s checks -p "test_*.py"
npm --prefix frontend run build
```

Git содержит исходники и файлы сборки. Модели, runtime, зависимости, базы, токены, личные заметки и локальные эксперименты остаются в рабочем окружении. Карта модулей и правила разработки находятся в [AGENTS.md](AGENTS.md).
