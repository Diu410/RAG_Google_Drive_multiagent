import {useEffect, useState} from 'react';
import {api} from './api';
import type {Action} from './assistant';

const labels: Record<string,string> = {
  LOCAL_SYSTEM:'Системные ресурсы', LOCAL_PROCESSES:'Список процессов', LOCAL_STAT:'Метаданные файла',
  LOCAL_SYMBOLS:'Структура Python', REPOSITORY_SYMBOLS:'Структура Python', LOCAL_WATCH:'Ожидание файла',
  LOCAL_CHECKS:'Каталог проверок', LOCAL_TERMINAL:'Открытие терминала', LOCAL_FOLDER:'Открытие папки', LOCAL_APP:'Запуск приложения',
  LOCAL_BROWSER:'Открытие адреса', LOCAL_WEB:'Поиск в браузере', LOCAL_HTML:'Снимок HTML',
  LOCAL_DIAGNOSE:'Диагностика нагрузки', LOCAL_APPS:'Установленные приложения',
  LOCAL_INSTALLED_APP:'Открытие приложения', LOCAL_APP_FOLDER:'Открытие папки в редакторе',
  LOCAL_WINDOWS:'Открытые окна', LOCAL_FOCUS:'Переключение на окно', LOCAL_CLOSE_WINDOW:'Запрос закрыть окно',
  LOCAL_DUPLICATES:'Поиск дубликатов', LOCAL_PREPARE_MOVE:'Предпросмотр переноса',
  LOCAL_PREPARE_RENAME:'Предпросмотр переименования', LOCAL_APPLY_MOVE:'Перенос файлов',
  LOCAL_UNDO_MOVE:'Отмена переноса', LOCAL_BACKGROUND_BUILD:'Сборка в фоне',
  LOCAL_WATCH_PDF:'Наблюдение за папкой', LOCAL_JOBS:'Список фоновых задач', LOCAL_JOB_LOG:'Вывод фоновой сборки',
  LOCAL_STOP_BUILD:'Остановка сборки', LOCAL_STOP_WATCH:'Остановка наблюдения',
  LOCAL_PDF_STATUS:'Проверка новых PDF', LOCAL_SYSTEM_ADVICE:'Совет по системному замеру',
  SELECT_DESKTOP_TOOL:'Выбор инструмента моделью', LOCAL_DEFAULT_BROWSER:'Открытие браузера по умолчанию',
  INSPECT_REPOSITORY:'Обзор проекта', READ_PROJECT_RULES:'Правила проекта',
  REPOSITORY_READ:'Чтение файла', REPOSITORY_SEARCH:'Поиск', REPOSITORY_SKILL:'Навык',
  REPOSITORY_EDIT:'Правка файла', REPOSITORY_WRITE:'Новый файл', REPOSITORY_CHECK:'Проверка проекта',
  REPOSITORY_REWRITE:'Правка файла',
  INVENTORY_SUMMARY:'Состав папки', SUMMARIZE_DOCUMENT_PART:'Подготовка пересказа',
  FINALIZE_SUMMARY:'Охват пересказа',
  DESCRIBE_SUMMARY:'Объяснение по журналу', INTERPRET_SOURCES:'Интерпретация модели',
  SYNTHESIZE_DIRECTORY_OVERVIEW:'Краткая картина папки',
  VERIFY_DOCUMENT_PART:'Сверка с источником', REPAIR_DOCUMENT_PART:'Исправление пересказа',
  REUSE_DOCUMENT_SUMMARY:'Сохранённый проверенный раздел',
  CREATE_DOCUMENT:'Подготовка документа', APPLY_DOCUMENT_CHANGE:'Сохранение документа',
  REVIEW_PREVIOUS_ACTION:'Проверка предыдущего действия',
};

function sourceChecks(value:unknown):{text:string;quote:string;supported:boolean}[]{
  if(!Array.isArray(value))return [];
  return value.flatMap(row=>{
    const claim=row?.claim;
    if(!claim||typeof claim.text!=='string')return [];
    return [{text:claim.text,quote:typeof claim.evidence_quote==='string'?claim.evidence_quote:'',
      supported:claim.status==='SUPPORTED'}];
  });
}

export function RepositoryTaskDetails({taskId}:{taskId:string}) {
  const [open,setOpen]=useState(false);
  const [actions,setActions]=useState<Action[]|null>(null);
  const [error,setError]=useState('');
  useEffect(()=>{
    if(!open||actions)return;
    let current=true;
    api<{actions:Action[]}>('/assistant/tasks/'+encodeURIComponent(taskId))
      .then(result=>{if(current)setActions(result.actions);})
      .catch(()=>{if(current)setError('Не удалось загрузить журнал действий.');});
    return ()=>{current=false;};
  },[open,actions,taskId]);
  return <details className="repository-task" onToggle={event=>setOpen(event.currentTarget.open)}>
    <summary>Действия, изменения и проверки</summary>
    {error&&<p>{error}</p>}
    {!actions&&!error&&<p>Загружаю журнал…</p>}
    {actions?.filter(action=>labels[action.action_type]).map(action=>{
      const data=(action.output?.data||{}) as Record<string,unknown>;
      const path=typeof data.path==='string'?data.path:typeof action.input.path==='string'?action.input.path:'';
      const checks=sourceChecks(action.action_type==='INTERPRET_SOURCES'&&Array.isArray(data.premises)
        ?data.premises.map(claim=>({claim})):action.action_type==='REPAIR_DOCUMENT_PART'?data.correction:data.review);
      return <div key={action.id} className="repository-action">
        <strong>{labels[action.action_type]}</strong>{path&&<> · <code>{path}</code></>}
        {action.status==='FAILED'&&<p>Действие не выполнено.</p>}
        {action.action_type==='INTERPRET_SOURCES'&&<p>Проверяются основания интерпретации, не доказывается её вывод.</p>}
        {action.action_type==='INVENTORY_SUMMARY'&&Array.isArray(data.sources)&&<p>Документов для пересказа: {data.sources.length}.</p>}
        {action.action_type==='FINALIZE_SUMMARY'&&<p>Проверенный пересказ: {String(data.covered_files)} из {String(data.total_files)} документов.
          {data.complete===true?' Все доступные части обработаны.':' Пересказ не завершён; пропуски указаны в ответе.'}</p>}
        {action.action_type==='VERIFY_DOCUMENT_PART'&&<p>{data.status==='SUPPORTED'
          ? 'Пересказ этой части проверен.' : 'Проверка этой части не завершена или содержит замечания.'}</p>}
        {checks.length>0&&<details><summary>Предложения и доказательства</summary>
          {checks.map((check,index)=><div key={index}>
            <p><strong>{check.supported?'Подтверждено':'Не подтверждено'}:</strong> {check.text}</p>
            {check.quote&&<blockquote>{check.quote}</blockquote>}
          </div>)}
        </details>}
        {typeof data.diff==='string'&&data.diff&&<pre>{data.diff}</pre>}
        {action.action_type==='REPOSITORY_CHECK'&&<>
          <p>{String(data.check||'')} · {data.passed?'Пройдена':'Не пройдена'} · код выхода {String(data.exit_code??'—')}
            {data.timed_out===true&&' · лимит времени'}{data.truncated===true&&' · вывод сокращён'}
            {data.output_complete===false&&' · поток вывода не завершился'}</p>
          {typeof data.output==='string'&&<pre>{data.output}</pre>}
        </>}
      </div>;
    })}
  </details>;
}
