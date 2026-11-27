import {useEffect, useState} from 'react';
import {api} from './api';

const examples = [
  'Почему компьютер тормозит?',
  'Покажи установленные приложения',
  'Покажи открытые окна',
  'Открой терминал здесь',
  'Найди одинаковые файлы',
  'Перенеси все PDF в папку Архив',
  'Сообщи, когда в папке появится новый PDF',
];

type Job = {id: string; kind: string; title: string; status: string; message: string; finished_at: number | null};
const active = (job: Job) => job.status === 'RUNNING' || job.status === 'STOPPING';

export function LocalDesktopControls({disabled, onPick}: {disabled: boolean; onPick: (phrase: string) => void}) {
  const [jobs, setJobs] = useState<Job[]>([]);
  const [dismissed, setDismissed] = useState<string[]>([]);
  const [error, setError] = useState('');

  useEffect(() => {
    const controller = new AbortController();
    let timer: number | undefined;
    const refresh = async () => {
      try {
        if (!document.hidden) {
          const result = await api<{jobs: Job[]}>('/api/local-jobs', {signal: controller.signal});
          if (!controller.signal.aborted) setJobs(result.jobs);
        }
      } catch {
        // The following poll handles transient backend restarts.
      } finally {
        if (!controller.signal.aborted) timer = window.setTimeout(refresh, 2000);
      }
    };
    void refresh();
    return () => {
      controller.abort();
      window.clearTimeout(timer);
    };
  }, []);

  async function stop(job: Job) {
    setError('');
    try {
      const result = await api<{cancelled: boolean}>('/api/local-jobs/' + encodeURIComponent(job.id) + '/cancel',
        {method: 'POST'});
      if (result.cancelled) {
        setJobs(rows => rows.map(row => row.id === job.id ? {...row, status: 'STOPPING', message: 'Останавливаю задачу.'} : row));
      }
    } catch {
      setError('Не удалось остановить задачу. Попробуйте ещё раз.');
    }
  }

  const latest = jobs.filter(job => job.finished_at && job.message && !dismissed.includes(job.id))
    .sort((first, second) => second.finished_at! - first.finished_at!)[0];
  return <div className="local-desktop-controls">
    {latest && <div className="local-job-notice" role="status">
      <span>{latest.message}</span>
      <button type="button" onClick={() => setDismissed(ids => [...ids.slice(-31), latest.id])}>Скрыть</button>
    </div>}
    <div className="local-desktop-links">
      <details>
        <summary>Что может Фортуна на компьютере</summary>
        <p>Выберите пример. Фраза появится в поле ввода, где её можно изменить.</p>
        <div className="local-examples">{examples.map(phrase =>
          <button type="button" key={phrase} disabled={disabled} onClick={event => {
            event.currentTarget.closest('details')?.removeAttribute('open');
            onPick(phrase);
          }}>{phrase}</button>
        )}</div>
      </details>
      {jobs.length > 0 && <details>
        <summary>Фоновые задачи ({jobs.filter(active).length})</summary>
        {error && <p role="alert">{error}</p>}
        <ul className="local-jobs">
          {jobs.slice(0, 8).map(job => <li key={job.id}>
            <span><b>{job.title}</b><br />{job.message || (job.kind === 'watch' ? 'Жду файл' : 'Выполняется')}</span>
            {active(job) && <button type="button" disabled={job.status === 'STOPPING'}
              onClick={() => void stop(job)}>Остановить</button>}
          </li>)}
        </ul>
      </details>}
    </div>
  </div>;
}
