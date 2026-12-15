import type {SessionRecord} from './ergo-engine';
const DB='ergokit_assessments',STORE='records',KEY='sessions';
function open():Promise<IDBDatabase>{
 return new Promise((resolve,reject)=>{
  const request=indexedDB.open(DB,1);
  request.onupgradeneeded=()=>{if(!request.result.objectStoreNames.contains(STORE))request.result.createObjectStore(STORE);};
  request.onsuccess=()=>resolve(request.result);
  request.onerror=()=>reject(request.error??Error('Could not open assessment storage'));
  request.onblocked=()=>reject(Error('Assessment database blocked by another window'));
 });
}
export async function loadSessions():Promise<SessionRecord[]|undefined>{
 const db=await open();
 try{return await new Promise((resolve,reject)=>{
  const tx=db.transaction(STORE,'readonly'),request=tx.objectStore(STORE).get(KEY);
  request.onsuccess=()=>resolve(request.result as SessionRecord[]|undefined);
  request.onerror=()=>reject(request.error);
  tx.onabort=()=>reject(tx.error??Error('Read aborted'));
 });}finally{db.close();}
}
/** Atomic replacement; only resolve once the entire transaction commits. */
export async function saveSessions(records:SessionRecord[]):Promise<void>{
 const db=await open();
 try{await new Promise<void>((resolve,reject)=>{
  const tx=db.transaction(STORE,'readwrite');
  tx.oncomplete=()=>resolve();tx.onerror=()=>reject(tx.error);tx.onabort=()=>reject(tx.error??Error('Write aborted'));
  tx.objectStore(STORE).put(records,KEY);
 });}finally{db.close();}
}
