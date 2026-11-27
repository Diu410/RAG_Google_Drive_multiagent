# Qwen3-4B: эксперимент MACaQ IQ4_XS против Q4_K_M

## Статус: подготовка, не установленная chat-модель

На 17 ноября 2026 готовый **Qwen/Qwen3-4B MACaQ IQ4_XS** не найден:
проверены официальный README/llamacpp guide, GitHub Releases (пусто), каталог
`huawei-csl` и поиск `Qwen3-4B-MACaQ` на Hugging Face. Это результат поиска,
не доказательство отсутствия всех неиндексируемых сторонних файлов.

- [Официальный проект](https://github.com/huawei-csl/MACaQ)
- [Инструкция llama.cpp](https://github.com/huawei-csl/MACaQ/blob/3810efca0b9e819c8eb51addd93c3c87225b7476/llamacpp/README.md)
- [Каталог Huawei](https://huggingface.co/huawei-csl)
- [GitHub Releases](https://github.com/huawei-csl/MACaQ/releases)

Зафиксированный commit: `3810efca0b9e819c8eb51addd93c3c87225b7476`.
Упоминание модели в примерах/графике не является ссылкой на скачиваемые веса.
`huawei-csl/Qwen3-4B-PreSINQ-GGUF` — **другой метод**, не MACaQ.
Опубликованный MACaQ-R Qwen3.6-35B-A3B — другая модель и другой workflow.
Обычная IQ4_XS также не подмена MACaQ.

Полный MACaQ применяет D1/Hadamard-преобразования и refinement кодовой книги;
IQ4_XS обозначает лишь кодек весов. Нужен **комплектный runtime Huawei**.
Совместимость MACaQ-R с обычным llama.cpp не означает совместимости полного
MACaQ. Нельзя переименовать обычный GGUF и добавить его в каталог как MACaQ.

В проект добавлен `scripts/macaq_experiment.py`: печатает планы команд подготовки
и сравнения, проверяет completion/метод/формат/Hadamard-64 и SHA-256 локального
артефакта по официальному `.recipe.json`. Это проверка целостности, **не** подпись
издателя, не полный разбор GGUF и не подтверждение базовой модели. Дополнительно
проверять архитектуру `qwen3`, исходный HF revision и происхождение обоих GGUF.
Скрипт не скачивает и не запускает код, не меняет `.env`, профиль, выбранную Gemma,
embeddings, SQLite/Chroma и `runtime/llama`. В UI MACaQ пока не зарегистрирована:
нет весов и проверки HTTP/JSON/tokenizer-интеграции с производственным провайдером.

## Оборудование и изоляция

RTX 4050 Laptop 6 ГБ, RAM 16 ГБ, i5-12500H:

- Инференс 4-битной 4B при контексте 4096 — разумный кандидат для проверки,
  **не гарантия** размещения или ускорения. Считать веса, KV-cache, compute buffers,
  память desktop/дисплея. Цифры скорости/VRAM до замеров неизвестны.
- FP16 4B сам по себе превышает 6 ГБ. Не начинать калибровку с `--gpu-layers 99`:
  сначала `--gpu-layers 0 --device cpu`, затем при необходимости частичный offload.
  Это не гарантирует достаточности 16 ГБ RAM: преобразования, статистики и VQ тоже
  требуют память. Для подготовки предпочтительна отдельная машина с большим RAM.
- Оставить ориентировочно **30–40 ГБ свободного диска** под HF, F16,
  промежуточный F16, статистики и оба результата; это запас, не измеренный пик.
- Compute capability Ada RTX 4050 — 8.9: **не использовать `--pdl`**,
  upstream требует >=9.0. Сначала тестировать без дополнительных Triton kernels.
- Официальные команды ниже — Linux/WSL2 + CUDA и Python 3.12. Нативная Windows
  сборка этого форка и его Python-wrapper здесь не проверена; рабочие Windows DLL
  не заменять. В WSL2 также проверить лимит RAM, swap и доступ GPU.
- Перед любыми реальными прогонами закрыть desktop/другие GPU inference-задачи.
  Запускать модели последовательно. Не останавливать чужие процессы автоматически.

## Подготовка по официальному dense-Qwen3 workflow

Все следующие команды выполняются **в отдельном Linux/WSL2 каталоге**, не в `.venv`
приложения. Сейчас они только предложены; скачивание/квантование не выполнялось.
Установить CUDA toolkit и зависимости сборки согласно upstream.

```bash
git clone https://github.com/huawei-csl/MACaQ.git
cd MACaQ
git checkout 3810efca0b9e819c8eb51addd93c3c87225b7476
python3.12 -m venv .venv-llamacpp
.venv-llamacpp/bin/python -m pip install -r requirements/llamacpp.txt
MACAQ_TOOLKIT=/usr/local/cuda
cmake -S llamacpp/llama.cpp -B llamacpp/llama.cpp/build \
  -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$MACAQ_TOOLKIT/bin/nvcc" \
  -DCUDAToolkit_ROOT="$MACAQ_TOOLKIT" -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build llamacpp/llama.cpp/build \
  --target llama-imatrix llama-quantize llama-completion llama-perplexity llama-bench -j 4
```

Скачать **именно Qwen/Qwen3-4B**, не имеющуюся в приложении Qwen3.5-4B.
Закрепить полученный source revision до конверсии:

```bash
.venv-llamacpp/bin/python - <<'PY'
from huggingface_hub import HfApi, snapshot_download
from pathlib import Path
revision = HfApi().model_info('Qwen/Qwen3-4B').sha
snapshot_download('Qwen/Qwen3-4B', revision=revision, local_dir='models/Qwen3-4B')
Path('models/qwen3-4b-source-revision.txt').write_text(revision + '\n')
PY
```

Подготовить репрезентативный UTF-8 `data/calibration.txt`. Не использовать тестовые
вопросы/ответы или просмотренную оценку для калибровки. Синтетический smoke-текст
из `examples/make_smoke_calibration.py` годится только для проверки интеграции,
а не заявления о качестве. Затем:

```bash
.venv-llamacpp/bin/python llamacpp/llama.cpp/convert_hf_to_gguf.py \
  models/Qwen3-4B --outtype f16 --outfile models/qwen3-4b-f16.gguf
.venv-llamacpp/bin/python llamacpp/macaq.py quantize \
  --model models/qwen3-4b-f16.gguf --hf models/Qwen3-4B \
  --calibration data/calibration.txt --format IQ4_XS --had-block 64 \
  --vq-sweeps 2 --device cpu --gpu 0 --gpu-layers 0 --threads 6 \
  --context 512 --ubatch 128 --chunks 32 \
  --output models/qwen3-4b-macaq-iq4_xs.gguf --work-dir work/qwen3-4b-macaq
llamacpp/llama.cpp/build/bin/llama-quantize models/qwen3-4b-f16.gguf \
  models/qwen3-4b-Q4_K_M.gguf Q4_K_M 6
```

Использовать свежие output/work пути. Сохранить `.recipe.json`, source revision,
хеши исходников/результатов и сборки. Базовый Q4_K_M производится из **того же**
непреобразованного F16, без MACaQ. CPU preparation медленнее; OOM/сбой — не успех.

Из корня «Фортуны» можно получить эквивалентный план (JSON-массивы argv, не shell):

```powershell
.venv\Scripts\python.exe scripts/macaq_experiment.py prepare-plan --root /path/to/MACaQ --python /path/to/MACaQ/.venv-llamacpp/bin/python
.venv\Scripts\python.exe scripts/macaq_experiment.py validate --model X:\experiment\qwen3-4b-macaq-iq4_xs.gguf
.venv\Scripts\python.exe scripts/macaq_experiment.py compare-plan --root /path/to/MACaQ --python /path/to/MACaQ/.venv-llamacpp/bin/python --prompt "Что нужно сделать, чтобы попасть в культ алчности?"
```

Пути Linux в выводе предназначены для запуска внутри Linux/WSL2. Сам генератор
плана работает стандартным Python и не требует установки MACaQ в проект.

## Протокол сравнения после появления весов

1. Проверить рецепт/хеш и source revision. Один bundled-runtime Huawei для обоих
   вариантов, одинаковые threads=6, GPU layers, контекст, batch/ubatch, KV тип,
   seed, thinking=off, лимит токенов и chat template. Сохранить `--help`, commit,
   CMake cache и SHA бинарников. Не считать разные runtime чистым эффектом квантования.
2. Выполнить `llama-bench` из `compare-plan`: отдельно prefill 512 и decode 128,
   по 4 повтора. Сохранять stdout/stderr целиком. Это микробенчмарк, не полный RAG.
   Не смешивать его фиксированный throughput с временем переменного ответа.
3. Запускать `macaq.py run` для одинаковых замороженных пользовательских запросов
   и дословных контекстов источников. Голый вопрос без документов **не RAG-тест**.
   Для quality сначала снять prompts текущего пайплайна на копиях данных,
   а затем replay одной и той же пары question/context без изменения текста.
   HTTP/JSON и full-pipeline adapter требуют отдельной проверки перед включением в UI.
4. Сэмплировать GPU до загрузки/во время inference, например отдельным терминалом:
   `nvidia-smi --query-gpu=timestamp,index,memory.used --format=csv -lms 200`.
   Сохранять абсолютный пик и idle baseline. Это общая память GPU, **не** точная
   process VRAM под WDDM; дискретные сэмплы могут пропустить краткий пик.
5. Разделить холодную загрузку, первый запрос/warmup, TTFT (если транспорт позволяет),
   decode ток/с и полное время ответа. Четыре прогона каждого запроса; порядок AB/BA,
   полная выгрузка перед другой моделью. Зафиксировать питание/TGP/температуру ноутбука.
6. Ручная оценка утверждений по источникам: правильность, полнота, ложные условия,
   выдуманные факты, корректный отказ. Статус собственного verifier не эталон.
   Отдельно учитывать обрывы/таймауты/OOM. Не засчитывать их как качественный отказ.

| Вариант | Decode ток/с | Prefill ток/с | VRAM idle/peak | Правильность по источникам |
| --- | --- | --- | --- | --- |
| Qwen3-4B Q4_K_M | не измерено | не измерено | не измерено | не оценено |
| Qwen3-4B MACaQ IQ4_XS | нет готового артефакта | не измерено | не измерено | не оценено |

Ни ускорение, ни выигрыш качества на целевом ноутбуке пока не подтверждены.
