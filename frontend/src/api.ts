/// <reference types="vite/client" />
let desktopBaseUrl: string | null = null;
let accessToken: string | null = null;

export function setApiAccessToken(value: string | null) {
  accessToken = value;
}

async function requestHeaders(options: RequestInit = {}) {
  if (!accessToken) {
    throw new Error('Доступ к локальному серверу инициализируется только настольным приложением. Перезапустите Фортуну.');
  }
  const headers = new Headers(options.headers);
  headers.set('X-Fortuna-Token', accessToken!);
  if (options.body && !(options.body instanceof FormData)) headers.set('Content-Type', 'application/json');
  return headers;
}

async function authenticatedFetch(path: string, options: RequestInit = {}) {
  const headers = await requestHeaders(options);
  return fetch(getApiBaseUrl() + path, {...options, headers});
}

export function setApiBaseUrl(value: string | null) {
  desktopBaseUrl = value?.replace(/\/$/, '') || null;
}

export function getApiBaseUrl() {
  if (desktopBaseUrl) return desktopBaseUrl;
  throw new Error('Адрес локального сервера доступен только через desktop IPC.');
}

export async function api<T>(path:string, options:RequestInit={}):Promise<T>{
  const response=await authenticatedFetch(path,options);
  if(!response.ok){
    const detail=await response.json().catch(()=>null);
    if((((path==='/assistant/input'||path==='/query'||path.startsWith('/agent/'))&&response.status>=400)||path.startsWith('/workspaces')||path.startsWith('/graph/')||path==='/api/chat-model'||path==='/upload-gdrive')&&typeof detail?.detail==='string')throw new Error(detail.detail);
    if(response.status===409&&path.startsWith('/chats/'))throw new Error('Диалог изменился. Откройте его заново перед сохранением.');
    const messages:Record<number,string>={401:'Подключение к серверу изменилось. Перезапустите приложение.',413:'Файл слишком большой.',422:'Проверьте содержимое запроса или файла.',503:'Сервис недоступен. Проверьте статус модели или подключение Google Drive.',502:'Не удалось получить ответ модели.',501:'Распознавание речи не настроено.'};
    throw new Error(messages[response.status] || `Не удалось выполнить действие (${response.status}).`);
  }
  return response.json();
}
export function post<T>(path:string,data:unknown){return api<T>(path,{method:'POST',body:JSON.stringify(data)});}
export async function upload(path:string,file:File){const body=new FormData();body.append('file',file);return api<any>(path,{method:'POST',body});}
export async function postBlob(path:string,data:unknown):Promise<Blob>{
  const options = {method:'POST',body:JSON.stringify(data)};
  const response=await authenticatedFetch(path,options);
  if(!response.ok)throw new Error((await response.json().catch(()=>null))?.detail||`Voice service unavailable (${response.status}).`);
  return response.blob();
}
export async function streamJsonLines(path:string,data:unknown,onEvent:(value:any)=>void,options:{signal?:AbortSignal;timeoutMs?:number}={}):Promise<void>{
  const timeout=options.timeoutMs ? AbortSignal.timeout(options.timeoutMs) : undefined;
  const signal=options.signal&&timeout ? AbortSignal.any([options.signal,timeout]) : options.signal||timeout;
  const request = {method:'POST',body:JSON.stringify(data),signal};
  const response=await authenticatedFetch(path,request);
  if(!response.ok)throw new Error((await response.json().catch(()=>null))?.detail||`Не удалось открыть поток ответа (${response.status}).`);
  if(!response.body)throw new Error('Браузер не поддерживает потоковый ответ.');
  const reader=response.body.getReader(),decoder=new TextDecoder();let pending='';
  try{while(true){const {done,value}=await reader.read();pending+=decoder.decode(value||new Uint8Array(),{stream:!done});const lines=pending.split('\n');pending=lines.pop()||'';for(const line of lines)if(line.trim())onEvent(JSON.parse(line));if(done)break;}}
  finally{reader.releaseLock();}
  if(pending.trim())onEvent(JSON.parse(pending));
}
