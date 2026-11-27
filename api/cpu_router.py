"""Optional CPU-only intent encoder. Scores select known routes, never permissions.

One resident ONNX session; one embedding per distinct text within a request.
No model download, CUDA provider, text generation, or persisted user-text cache.
"""
from contextvars import ContextVar
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import logging
import os
from pathlib import Path
import threading
import time
from llm_contract import check_execution, GenerationDeadlineExceeded

logger = logging.getLogger(__name__)
MODEL_REPO = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
MODEL_REVISION = 'e8f8c211226b894fcb81acc59f3b34ba3efd5f42'
MODEL_FILES = {
    'model.onnx': ('onnx/model_quint8_avx2.onnx', '98a01d88b7de996cdea58c32ca71208c09968d143798814b2ea09d3439dc334f'),
    'tokenizer.json': ('tokenizer.json', '2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8'),
}

# Generic intent examples, not document facts, benchmark queries or permissions.
EXAMPLES = {
    'information': (
        'Объясни условия получения разрешения.', 'Помоги понять требования к участию.',
        'Хочу разобраться, как устроен этот процесс.', 'Расскажи, что говорится о порядке подачи заявки.',
        'Нужна информация о правилах обслуживания.', 'Объясни смысл описанного в материалах.',
        'Мне непонятно, кто отвечает за эту работу.', 'Что известно о назначении организации?',
        'Explain the requirements for participation.', 'Help me understand the procedure described in the documents.'),
    'fact': (
        'Укажи точную стоимость услуги.', 'Как называется организация?', 'Сколько весит устройство?',
        'Назови дату начала проекта.', 'Мне нужен номер договора.', 'Какой идентификатор указан?',
        'What is the project code?', 'Tell me the exact phone number.'),
    'analysis': (
        'Оцени риски и ограничения предложенного решения.', 'Разбери причины и последствия ситуации.',
        'Нужен подробный анализ преимуществ и недостатков.', 'Проанализируй взаимные противоречия источников.',
        'Analyze the risks and possible consequences.'),
    'comparison': (
        'Сопоставь содержание двух документов.', 'Чем отличаются эти предложения?',
        'Сравни условия разных договоров.', 'Compare the two proposals and explain their differences.'),
    'graph': (
        'Какие связи существуют между организациями?', 'Как связаны указанные участники?',
        'Покажи цепочку отношений между компаниями.', 'Explain the relationships between the named projects.'),
    'social': (
        'Привет, как настроение?', 'Спасибо за помощь!', 'Давай немного поболтаем.',
        'Как твои дела сегодня?', 'Hello, how are you?', 'Thanks, that was helpful.'),
    'creative': (
        'Придумай вымышленную сказку.', 'Напиши фантастический рассказ.',
        'Сочини стихотворение о море.', 'Invent a fictional story about a robot.'),
    'convert': (
        'Нужна копия текущего файла в PDF.', 'Хочу получить этот документ в формате DOCX.',
        'Сделай PDF-копию открытого документа.', 'Мне нужна копия этого документа в HTML.',
        'Переведи этот файл в формат TXT.', 'Please convert the active document to PDF.'),
    'create': (
        'Составь новый документ по материалам.', 'Напиши справку и сохрани её в PDF.',
        'Нужен файл с новым описанием процесса.', 'Создай отчёт о результатах исследования.',
        'Подготовь PDF с объяснением темы.', 'Create a new report using the sources.'),
    'edit': (
        'Замени указанный текст в файле.', 'Исправь опечатку в документе.',
        'Отредактируй содержимое заметки.', 'Replace the old phrase with the new one.'),
    'read': (
        'Прочитай содержимое файла.', 'Выведи текст выбранного документа.',
        'Покажи строки из исходного файла.', 'Read the selected file.'),
    'open': (
        'Открой файл в приложении.', 'Запусти просмотр этого документа.',
        'Открой второй найденный документ.', 'Open the first document.'),
    'metadata': (
        'Когда файл был изменён на диске?', 'Покажи размер и расширение файла.',
        'Нужны системные даты документов.', 'What is the file modification time?'),
    'workflow': (
        'Сначала найди файл, затем открой его.', 'Прочитай документ, после этого создай новый отчёт.',
        'Найди свежую версию, сравни с прежней и открой.', 'First search the documents, then save a report.'),
    'unsupported': (
        'Удали документ.', 'Переименуй файл.', 'Перемести папку на другой диск.',
        'Открой сайт в браузере.', 'Найди свежие новости в интернете.', 'Delete the folder and all files.'),
    'history': (
        'Что я просил раньше?', 'Напомни наши договорённости.', 'Какие ограничения я назвал?',
        'What did I ask you to do before?'),
}

_trace = ContextVar('cpu_routing_trace', default=None)
_lock = threading.RLock()
_service = None
_failure = None


def enabled():
    return os.getenv('CPU_ROUTER_ENABLED', 'true').strip().casefold() in {'true', '1', 'yes', 'on'}


def begin_trace():
    return _trace.set({'cache': {}, 'events': []} if enabled() else None)


def end_trace(token):
    _trace.reset(token)


def trace_info():
    value = _trace.get()
    return {'events': list(value['events'])} if value and value['events'] else None


@dataclass(frozen=True)
class Intent:
    label: str
    similarity: float
    margin: float


def choose(scores, minimum=.66, margin=.06):
    """Cosine scores are NOT calibrated probabilities. Unknown means LLM fallback."""
    ranked = sorted(scores.items(), key=lambda row: row[1], reverse=True)
    if len(ranked) < 2:
        return None
    (label, first), (_, second) = ranked[:2]
    if first < minimum or first - second < margin:
        return None
    return Intent(label, float(first), float(first - second))


class IntentEncoder:
    def __init__(self, directory, threads=1):
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer
        self.np = np
        self.lock = threading.RLock()
        directory = Path(directory)
        for name, (_, expected) in MODEL_FILES.items():
            with (directory / name).open('rb') as stream:
                actual = hashlib.file_digest(stream, 'sha256').hexdigest()
            if actual != expected:
                raise ValueError('CPU router model checksum mismatch')
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, min(2, int(threads)))
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.add_session_config_entry('session.intra_op.allow_spinning', '0')
        options.add_session_config_entry('session.inter_op.allow_spinning', '0')
        self.session = ort.InferenceSession(str(directory / 'model.onnx'), sess_options=options,
                                           providers=['CPUExecutionProvider'])
        if self.session.get_providers() != ['CPUExecutionProvider']:
            raise RuntimeError('CPU router must use only CPUExecutionProvider')
        self.tokenizer = Tokenizer.from_file(str(directory / 'tokenizer.json'))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.input_names = {row.name for row in self.session.get_inputs()}
        if not {'input_ids', 'attention_mask'} <= self.input_names or self.input_names - {
                'input_ids', 'attention_mask', 'token_type_ids'}:
            raise ValueError('Unexpected CPU router encoder inputs')
        self.labels, vectors = [], []
        for label, examples in EXAMPLES.items():
            for text in examples:
                self.labels.append(label)
                vectors.append(self.embed(text))
        self.prototypes = np.stack(vectors)
        self.name_vectors = OrderedDict()

    def embed(self, text):
        check_execution()
        np = self.np
        encoding = self.tokenizer.encode(text)
        if len(encoding.ids) > 128:
            raise ValueError('CPU router input too long; no silent truncation')
        inputs = {'input_ids': np.asarray([encoding.ids], dtype=np.int64),
                  'attention_mask': np.asarray([encoding.attention_mask], dtype=np.int64),
                  'token_type_ids': np.asarray([encoding.type_ids], dtype=np.int64)}
        output = self.session.run(None, {k: v for k, v in inputs.items() if k in self.input_names})[0]
        if output.ndim != 3 or output.shape[-1] != 384:
            raise ValueError('Unexpected CPU router encoder output')
        mask = inputs['attention_mask'][..., None]
        vector = (output * mask).sum(axis=1)[0] / max(float(mask.sum()), 1)
        return vector / max(float(np.sqrt(np.sum(vector * vector))), 1e-12)

    def scores(self, text):
        with self.lock:
            # Avoid a BLAS thread pool for this small similarity table.
            values = (self.prototypes * self.embed(text)[None, :]).sum(axis=1)
        return {label: max(float(value) for key, value in zip(self.labels, values) if key == label)
                for label in EXAMPLES}

    def name_similarities(self, text, names):
        # Names only, bounded in-memory LRU; no query cache or document content.
        with self.lock:
            query = self.embed(text)
            vectors = []
            for name in names:
                check_execution()
                if name not in self.name_vectors:
                    self.name_vectors[name] = self.embed(name)
                self.name_vectors.move_to_end(name)
                vectors.append(self.name_vectors[name])
                while len(self.name_vectors) > 512:
                    self.name_vectors.popitem(last=False)
            return [float((vector * query).sum()) for vector in vectors]


def get_encoder():
    global _service, _failure
    from settings import DATA_DIR
    directory = Path(os.getenv('CPU_ROUTER_MODEL_DIR', str(DATA_DIR / 'models/router-minilm')))
    if not directory.is_absolute():
        directory = DATA_DIR / directory
    if not all((directory / name).is_file() for name in MODEL_FILES):
        return None
    with _lock:
        if _service is None and _failure is None:
            try:
                _service = IntentEncoder(directory, os.getenv('CPU_ROUTER_THREADS', '1'))
            except GenerationDeadlineExceeded:
                raise
            except Exception as exc:
                _failure = type(exc).__name__
                logger.warning('CPU router unavailable (%s); keeping the existing routing', _failure)
        return _service


def classify(question, stage):
    if not enabled() or not question.strip() or len(question) > 1600:
        return None
    check_execution()
    started = time.perf_counter()
    trace = _trace.get()
    cached = trace is not None and question in trace['cache']
    result = None
    reason = 'uncertain'
    try:
        if cached:
            result = trace['cache'][question]
        else:
            encoder = get_encoder()
            if encoder is None:
                return None
            result = choose(encoder.scores(question))
            if trace is not None:
                trace['cache'][question] = result
        reason = 'classified' if result else 'uncertain'
    except GenerationDeadlineExceeded:
        raise
    except Exception as exc:
        reason = type(exc).__name__
    check_execution()
    if trace is not None:
        trace['events'].append({'stage': stage, 'label': result.label if result else None,
            'similarity': result.similarity if result else None, 'margin': result.margin if result else None,
            'reason': reason, 'cache_hit': cached, 'seconds': time.perf_counter() - started})
    return result


def name_similarities(text, names):
    if not enabled() or not names or len(names) > 128 or len(text) > 180:
        return None
    check_execution()
    try:
        encoder = get_encoder()
        if encoder is None:
            return None
        values = encoder.name_similarities(text, names)
        check_execution()
        return values
    except GenerationDeadlineExceeded:
        raise
    except Exception:
        return None
