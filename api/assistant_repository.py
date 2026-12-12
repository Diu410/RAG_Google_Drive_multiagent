"""Additive, transactional SQLite migration and execution persistence."""
import json
import uuid
from contextlib import closing

from assistant_models import Action, Session, Task, TaskStatus, utc_now
from db_utils import get_db_connection


class AssistantRepository:
    def __init__(self, connection_factory=get_db_connection):
        self.connection_factory = connection_factory
        self.migrate()

    def migrate(self):
        # Separate statements keep DDL + backfill + migration marker atomic.
        with closing(self.connection_factory()) as conn, conn:
            conn.execute('BEGIN IMMEDIATE')
            conn.execute('CREATE TABLE IF NOT EXISTS assistant_migrations (version INTEGER PRIMARY KEY)')
            conn.execute('''CREATE TABLE IF NOT EXISTS assistant_responses (
                task_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, request_id TEXT,
                request_fingerprint TEXT NOT NULL, response TEXT NOT NULL,
                UNIQUE(session_id, request_id))''')
            conn.execute('''CREATE TABLE IF NOT EXISTS assistant_history_scopes (
                log_id INTEGER PRIMARY KEY, scope_key TEXT NOT NULL)''')
            conn.execute('''CREATE TABLE IF NOT EXISTS assistant_context_origins (
                session_id TEXT PRIMARY KEY, scope_key TEXT NOT NULL)''')
            conn.execute('''CREATE TABLE IF NOT EXISTS assistant_context_checkpoints (
                session_id TEXT NOT NULL, scope_key TEXT NOT NULL, epoch INTEGER NOT NULL,
                version INTEGER NOT NULL, state TEXT NOT NULL, updated_at TEXT NOT NULL,
                PRIMARY KEY(session_id,scope_key,epoch))''')
            if conn.execute('SELECT 1 FROM assistant_migrations WHERE version=1').fetchone():
                conn.execute('''CREATE TABLE IF NOT EXISTS assistant_pending_plans (
                    session_id TEXT PRIMARY KEY REFERENCES assistant_sessions(id) ON DELETE CASCADE,
                    state TEXT NOT NULL, updated_at TEXT NOT NULL)''')
                return
            conn.execute('''CREATE TABLE assistant_sessions (
                id TEXT PRIMARY KEY, chat_id TEXT UNIQUE, created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL, status TEXT NOT NULL, metadata TEXT NOT NULL)''')
            statuses = "('PENDING','RUNNING','COMPLETED','FAILED','CANCELLED')"
            conn.execute(f'''CREATE TABLE assistant_tasks (
                id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES assistant_sessions(id),
                user_input TEXT NOT NULL, task_type TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN {statuses}), created_at TEXT NOT NULL,
                started_at TEXT, completed_at TEXT, error TEXT, metadata TEXT NOT NULL)''')
            conn.execute(f'''CREATE TABLE assistant_actions (
                id TEXT PRIMARY KEY, task_id TEXT NOT NULL REFERENCES assistant_tasks(id),
                action_type TEXT NOT NULL, status TEXT NOT NULL CHECK(status IN {statuses}),
                input TEXT NOT NULL, output TEXT NOT NULL, started_at TEXT, completed_at TEXT, error TEXT)''')
            conn.execute('CREATE INDEX assistant_tasks_session ON assistant_tasks(session_id, created_at)')
            conn.execute('CREATE INDEX assistant_actions_task ON assistant_actions(task_id)')
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            now = utc_now()
            if 'workspace_chats' in tables:
                for row in conn.execute('SELECT id, data, updated_at FROM workspace_chats').fetchall():
                    try:
                        data = json.loads(row['data'])
                    except (ValueError, TypeError):
                        continue
                    sid = data.get('session_id') or str(uuid.uuid4())
                    conn.execute('''INSERT OR IGNORE INTO assistant_sessions
                        (id,chat_id,created_at,updated_at,status,metadata) VALUES(?,?,?,?,?,?)''',
                                 (sid, row['id'], row['updated_at'], row['updated_at'], 'ACTIVE', '{}'))
            if 'application_logs' in tables:
                conn.execute('''INSERT OR IGNORE INTO assistant_sessions
                    SELECT session_id, NULL, COALESCE(MIN(created_at), ?),
                    COALESCE(MAX(created_at), ?), 'ACTIVE', '{}' FROM application_logs
                    WHERE session_id IS NOT NULL AND session_id != '' GROUP BY session_id''', (now, now))
            conn.execute('INSERT INTO assistant_migrations VALUES(1)')
            conn.execute('''CREATE TABLE IF NOT EXISTS assistant_pending_plans (
                session_id TEXT PRIMARY KEY REFERENCES assistant_sessions(id) ON DELETE CASCADE,
                state TEXT NOT NULL, updated_at TEXT NOT NULL)''')

    def ensure_session(self, session_id=None, chat_id=None, metadata=None):
        with closing(self.connection_factory()) as conn, conn:
            conn.execute('BEGIN IMMEDIATE')
            if chat_id and conn.execute("SELECT 1 FROM sqlite_master WHERE name='deleted_chats'").fetchone():
                if conn.execute('SELECT 1 FROM deleted_chats WHERE id=?', (chat_id,)).fetchone():
                    raise ValueError('This chat was deleted; create a new chat')
            row = conn.execute('SELECT * FROM assistant_sessions WHERE chat_id=?', (chat_id,)).fetchone() if chat_id else None
            if row and session_id and row['id'] != session_id:
                raise ValueError('Chat is already associated with another session')
            if not row and session_id:
                row = conn.execute('SELECT * FROM assistant_sessions WHERE id=?', (session_id,)).fetchone()
            # Chats may be imported/created after the schema migration. Reuse
            # their historical model session instead of silently losing context.
            if not row and chat_id and not session_id and conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='workspace_chats'").fetchone():
                chat = conn.execute('SELECT data FROM workspace_chats WHERE id=?', (chat_id,)).fetchone()
                if chat:
                    session_id = json.loads(chat['data']).get('session_id')
                    if session_id:
                        row = conn.execute('SELECT * FROM assistant_sessions WHERE id=?', (session_id,)).fetchone()
            if row:
                if chat_id and row['chat_id'] and row['chat_id'] != chat_id:
                    raise ValueError('Session is already associated with another chat')
                conn.execute('UPDATE assistant_sessions SET updated_at=?, chat_id=COALESCE(chat_id,?) WHERE id=?',
                             (utc_now(), chat_id, row['id']))
                sid = row['id']
            else:
                sid = session_id or str(uuid.uuid4())
                now = utc_now()
                conn.execute('''INSERT INTO assistant_sessions
                    (id,chat_id,created_at,updated_at,status,metadata) VALUES(?,?,?,?,?,?)''',
                             (sid, chat_id, now, now, 'ACTIVE', json.dumps(metadata or {})))
            return self._decode(Session, conn.execute('SELECT * FROM assistant_sessions WHERE id=?', (sid,)).fetchone())

    @staticmethod
    def _decode(model, row):
        if row is None:
            raise LookupError(f'{model.__name__} not found')
        data = dict(row)
        for field in ('metadata', 'input', 'output'):
            if field in data:
                data[field] = json.loads(data[field])
        return model(**data)

    def _insert(self, table, record):
        data = record.model_dump(mode='json')
        for field in ('metadata', 'input', 'output'):
            if field in data:
                data[field] = json.dumps(data[field], ensure_ascii=False)
        with closing(self.connection_factory()) as conn, conn:
            conn.execute('PRAGMA foreign_keys=ON')
            conn.execute(f'INSERT INTO {table} ({",".join(data)}) VALUES ({",".join("?" for _ in data)})', tuple(data.values()))
        return record

    def create_task(self, session_id, user_input, metadata=None):
        return self._insert('assistant_tasks', Task(id=str(uuid.uuid4()), session_id=session_id,
            user_input=user_input, created_at=utc_now(), metadata=metadata or {}))

    def recover_interrupted_tasks(self):
        """A previous process cannot still own PENDING/RUNNING executions."""
        with closing(self.connection_factory()) as conn, conn:
            for table in ('assistant_actions', 'assistant_tasks'):
                conn.execute(f'''UPDATE {table} SET status='FAILED', completed_at=?,
                    error='Execution interrupted by backend restart'
                    WHERE status IN ('PENDING','RUNNING')''', (utc_now(),))

    def create_action(self, task_id, action_type, inputs=None):
        return self._insert('assistant_actions', Action(id=str(uuid.uuid4()), task_id=task_id,
            action_type=action_type, input=inputs or {}))

    def last_file_action(self, session_id, workspace_id, *, created=False):
        """Read completed file effects, scoped to the original chat and workspace.

        Created artifacts come from an applied create/conversion, never a
        preview, a filename suggested by the model or the assistant's prose.
        This also recovers artifacts from turns preceding a backend upgrade.
        """
        with closing(self.connection_factory()) as conn:
            rows = conn.execute(f'''SELECT a.input,a.output,a.task_id,a.action_type
                FROM assistant_actions a JOIN assistant_tasks t ON t.id=a.task_id
                WHERE t.session_id=? AND a.status='COMPLETED' AND a.action_type=?
                ORDER BY a.completed_at DESC,a.rowid DESC''',
                (session_id,'APPLY_DOCUMENT_CHANGE' if created else 'OPEN_FILE'))
            for row in rows:
                try:
                    inputs, output = json.loads(row['input']), json.loads(row['output'])
                    data = output.get('data',output)
                    if inputs.get('workspace_id') != workspace_id or output.get('success') is False:
                        continue
                    path = data.get('path') or inputs.get('path')
                    if not isinstance(path,str) or not path or (created and data.get('applied') is not True):
                        continue
                    if created:
                        # Confirmation may be a separate turn from preparation.
                        # Old journal entries predate `operation`: every applied
                        # edit records its backup; every new output records None.
                        operation = data.get('operation')
                        if operation != 'create' and (operation is not None
                                or 'backup_path' not in data or data['backup_path'] is not None):
                            continue
                    return {'path':path,'task_id':row['task_id'],'action_type':row['action_type']}
                except (ValueError,TypeError,AttributeError):
                    continue
        return None

    def last_system_observation(self, session_id, workspace_id, current_task_id):
        """Allow an elliptical follow-up only after the immediately preceding turn."""
        with closing(self.connection_factory()) as conn:
            row = conn.execute('''SELECT t.user_input,a.action_type,a.input,a.output FROM assistant_tasks t
                JOIN assistant_actions a ON a.task_id=t.id
                WHERE t.id=(SELECT id FROM assistant_tasks WHERE session_id=? AND id<>?
                             ORDER BY created_at DESC,rowid DESC LIMIT 1)
                AND t.status='COMPLETED' AND a.status='COMPLETED'
                AND a.action_type IN ('LOCAL_SYSTEM','LOCAL_DIAGNOSE')
                ORDER BY a.rowid DESC LIMIT 1''', (session_id, current_task_id)).fetchone()
        if not row:
            return None
        try:
            inputs, output = json.loads(row['input']), json.loads(row['output'])
            data = output.get('data')
            if inputs.get('workspace_id') == workspace_id and isinstance(data, dict):
                return {'question': row['user_input'], 'kind': row['action_type'], 'measurement': data}
        except (ValueError, TypeError, AttributeError):
            pass
        return None

    def save_pending_plan(self, session_id, state):
        with closing(self.connection_factory()) as conn, conn:
            conn.execute('''INSERT INTO assistant_pending_plans(session_id,state,updated_at) VALUES(?,?,?)
                ON CONFLICT(session_id) DO UPDATE SET state=excluded.state, updated_at=excluded.updated_at''',
                         (session_id, json.dumps(state, ensure_ascii=False), utc_now()))

    def last_document_search(self, session_id):
        """Latest completed search in this chat; an empty result supersedes old hits."""
        with closing(self.connection_factory()) as conn:
            row = conn.execute('''SELECT a.output,a.action_type FROM assistant_actions a
                JOIN assistant_tasks t ON t.id=a.task_id WHERE t.session_id=?
                AND a.status='COMPLETED' AND t.status='COMPLETED'
                AND a.action_type IN ('SEARCH_DOCUMENTS','CLEAR_DOCUMENT_SEARCH')
                ORDER BY a.completed_at DESC,a.rowid DESC LIMIT 1''', (session_id,)).fetchone()
        if not row or row['action_type']=='CLEAR_DOCUMENT_SEARCH':
            return None
        return json.loads(row['output']).get('data')

    def pending_plan(self, session_id):
        with closing(self.connection_factory()) as conn:
            row = conn.execute('SELECT state FROM assistant_pending_plans WHERE session_id=?',
                               (session_id,)).fetchone()
            return json.loads(row['state']) if row else None

    def last_summary(self, session_id, workspace_id, source_scope):
        from workspace_source_scope import WorkspaceSourceScope
        def key(value):
            return WorkspaceSourceScope.model_validate(value).fingerprint() if value is not None else None
        with closing(self.connection_factory()) as conn:
            rows = conn.execute('''SELECT a.output,a.task_id,a.action_type FROM assistant_actions a
                JOIN assistant_tasks t ON t.id=a.task_id WHERE t.session_id=? AND a.status='COMPLETED'
                AND a.action_type IN ('FINALIZE_SUMMARY','CREATE_DOCUMENT')
                ORDER BY a.completed_at DESC,a.rowid DESC LIMIT 50''',(session_id,)).fetchall()
            for row in rows:
                data = json.loads(row['output']).get('data', {})
                report = data.get('document_verification', data)
                if report.get('mode') != 'DIRECTORY_SUMMARY':continue
                if row['action_type']=='CREATE_DOCUMENT' and data.get('path'):
                    report['excluded'] = list(dict.fromkeys(report.get('excluded',[])+[data['path']]))
                inventory = conn.execute("SELECT input FROM assistant_actions WHERE task_id=? AND action_type='INVENTORY_SUMMARY' LIMIT 1",
                                         (row['task_id'],)).fetchone()
                if not inventory or json.loads(inventory['input']).get('workspace_id') != workspace_id:continue
                # The latest task in this workspace wins; do not skip a changed
                # selection and accidentally resume an older matching task.
                return {'task_id':row['task_id'],'report':report,
                        'scope_matches':key(report.get('source_scope')) == key(source_scope)}
        return None

    def last_answer_topic(self, session_id, workspace_id, source_scope):
        return self.last_workspace_contract(session_id, workspace_id, source_scope).get('topic', '')

    def previous_user_input(self, session_id, task_id):
        with closing(self.connection_factory()) as conn:
            row = conn.execute('''SELECT user_input FROM assistant_tasks
                WHERE session_id=? AND rowid < (SELECT rowid FROM assistant_tasks WHERE id=?)
                ORDER BY rowid DESC LIMIT 1''', (session_id, task_id)).fetchone()
        return row[0] if row else ''

    def last_workspace_contract(self, session_id, workspace_id, source_scope):
        from query_router import QueryStrategy, route_by_rules
        from workspace_source_scope import WorkspaceSourceScope
        def key(value):
            return WorkspaceSourceScope.model_validate(value).fingerprint() if value is not None else None
        with closing(self.connection_factory()) as conn:
            rows = conn.execute("SELECT metadata FROM assistant_tasks WHERE session_id=? AND status='COMPLETED' ORDER BY completed_at DESC,rowid DESC LIMIT 20",
                                (session_id,)).fetchall()
        for row in rows:
            contract = json.loads(row['metadata']).get('answer_contract',{})
            if not contract:continue
            if contract.get('workspace_id') != workspace_id:
                break
            if key(contract.get('source_scope')) != key(source_scope):
                break
            if contract.get('source') == 'WORKSPACE':
                return contract
            if contract.get('source') == 'EXECUTION':
                continue
            if contract.get('source') == 'CONVERSATION':
                route = route_by_rules(contract.get('question', ''))
                if route and route.strategy == QueryStrategy.GENERAL_CHAT:
                    continue
            break
        return {}

    def clear_pending_plan(self, session_id):
        with closing(self.connection_factory()) as conn, conn:
            conn.execute('DELETE FROM assistant_pending_plans WHERE session_id=?', (session_id,))

    def get_task(self, task_id):
        with closing(self.connection_factory()) as conn:
            return self._decode(Task, conn.execute('SELECT * FROM assistant_tasks WHERE id=?', (task_id,)).fetchone())

    def update_task_metadata(self, task, **values):
        task.metadata.update(values)
        with closing(self.connection_factory()) as conn, conn:
            conn.execute('UPDATE assistant_tasks SET metadata=? WHERE id=?',
                (json.dumps(task.metadata,ensure_ascii=False),task.id))

    @staticmethod
    def _request_fingerprint(request):
        data = {'question': request.question, 'workspace_id': request.workspace_id,
            'graph_selection': request.graph_selection.model_dump(mode='json') if request.graph_selection else None}
        if request.source_scope is not None:
            data['source_scope'] = request.source_scope.fingerprint()
        if request.workspace_directory is not None:
            data['workspace_directory'] = request.workspace_directory
        if request.rag_answer_mode != 'strict':
            data['rag_answer_mode'] = request.rag_answer_mode
        return json.dumps(data, sort_keys=True, ensure_ascii=False)

    def saved_response(self, session_id, request):
        if not request.request_id:
            return None
        with closing(self.connection_factory()) as conn:
            row = conn.execute('SELECT r.* FROM assistant_responses r JOIN assistant_tasks t ON t.id=r.task_id '
                "WHERE r.session_id=? AND r.request_id=? AND t.status='COMPLETED'",
                (session_id, request.request_id)).fetchone()
        if not row:
            return None
        if row['request_fingerprint'] != self._request_fingerprint(request):
            raise ValueError('Request id was already used with different answer parameters')
        from pydantic_models import QueryResponse
        response = QueryResponse.model_validate_json(row['response'])
        response.task_status = TaskStatus.COMPLETED
        response.actions = self.actions(row['task_id'])
        return response

    def save_response(self, request, response, task):
        """Commit visible chat, inference history and recoverable result together."""
        from chat_store import ensure_chat_schema, append_response
        from db_utils import get_knowledge_epoch
        from llm_contract import current_scope, GenerationCancelled
        now = utc_now()
        with closing(self.connection_factory()) as conn, conn:
            conn.execute('BEGIN IMMEDIATE')
            ensure_chat_schema(conn)
            response.chat_version = append_response(conn, request, response)
            inserted=conn.execute('INSERT INTO application_logs(session_id,user_query,gpt_response,model,knowledge_epoch) '
                'VALUES(?,?,?,?,?)', (response.session_id, request.question, response.answer,
                                     request.model.value, get_knowledge_epoch(conn)))
            conn.execute('INSERT INTO assistant_history_scopes(log_id,scope_key) VALUES(?,?)',
                (inserted.lastrowid,request.workspace_id or 'LIBRARY'))
            conn.execute('INSERT OR IGNORE INTO assistant_context_origins(session_id,scope_key) VALUES(?,?)',
                (response.session_id,request.workspace_id or 'LIBRARY'))
            scope = current_scope.get()
            if scope and scope.cancelled.is_set():
                raise GenerationCancelled()
            changed = conn.execute("UPDATE assistant_tasks SET status='COMPLETED',completed_at=? WHERE id=? AND status='RUNNING'",
                                   (now, task.id))
            if changed.rowcount != 1:
                raise ValueError('Task changed while saving the response')
            conn.execute('UPDATE assistant_sessions SET updated_at=? WHERE id=?', (now, response.session_id))
            response.task_status = TaskStatus.COMPLETED
            conn.execute('INSERT INTO assistant_responses(task_id,session_id,request_id,request_fingerprint,response) '
                'VALUES(?,?,?,?,?)', (response.task_id, response.session_id, request.request_id,
                    self._request_fingerprint(request), response.model_dump_json()))
        task.status = TaskStatus.COMPLETED
        task.completed_at = now

    def actions(self, task_id):
        with closing(self.connection_factory()) as conn:
            return [self._decode(Action, row) for row in conn.execute(
                'SELECT * FROM assistant_actions WHERE task_id=? ORDER BY rowid', (task_id,))]

    def transition(self, record, status, *, error=None, output=None):
        table = 'assistant_tasks' if isinstance(record, Task) else 'assistant_actions'
        allowed = {TaskStatus.PENDING: {TaskStatus.RUNNING, TaskStatus.CANCELLED},
                   TaskStatus.RUNNING: {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED}}
        if status not in allowed.get(record.status, set()):
            raise ValueError(f'Invalid transition: {record.status} -> {status}')
        changes = {'status': status.value}
        changes['started_at' if status == TaskStatus.RUNNING else 'completed_at'] = utc_now()
        if error:
            changes['error'] = error[:500]
        if output is not None and isinstance(record, Action):
            changes['output'] = json.dumps(output, ensure_ascii=False)
        with closing(self.connection_factory()) as conn, conn:
            cursor = conn.execute(f'UPDATE {table} SET {",".join(k+"=?" for k in changes)} WHERE id=? AND status=?',
                                 (*changes.values(), record.id, record.status.value))
            if cursor.rowcount != 1:
                raise ValueError('Execution state changed concurrently')
            if isinstance(record, Task):
                conn.execute('UPDATE assistant_sessions SET updated_at=? WHERE id=?', (utc_now(), record.session_id))
        for key, value in changes.items():
            setattr(record, key, status if key == 'status' else output if key == 'output' else value)
