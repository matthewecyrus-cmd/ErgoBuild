/** Local video storage. Close each connection after committed operations. */
const DB_NAME='ergokit_videos',STORE='videos';
function openDB():Promise<IDBDatabase>{
 return new Promise((resolve,reject)=>{
  const r=indexedDB.open(DB_NAME,1);r.onupgradeneeded=()=>{if(!r.result.objectStoreNames.contains(STORE))r.result.createObjectStore(STORE);};
  r.onsuccess=()=>resolve(r.result);r.onerror=()=>reject(r.error);r.onblocked=()=>reject(Error('Video storage blocked by another window'));
 });
}
async function transact<T>(mode:IDBTransactionMode,operation:(store:IDBObjectStore)=>IDBRequest<T>):Promise<T>{
 const db=await openDB();
 try{return await new Promise<T>((resolve,reject)=>{
  const tx=db.transaction(STORE,mode),r=operation(tx.objectStore(STORE));
  tx.oncomplete=()=>resolve(r.result);tx.onerror=()=>reject(tx.error);tx.onabort=()=>reject(tx.error??Error('Video transaction aborted'));
 });}finally{db.close();}
}
export async function saveVideo(sessionId:string,blob:Blob){await transact('readwrite',s=>s.put(blob,sessionId));}
export async function loadVideo(sessionId:string):Promise<string|null>{const blob=await transact('readonly',s=>s.get(sessionId));return blob instanceof Blob?URL.createObjectURL(blob):null;}
export async function deleteVideo(sessionId:string){await transact('readwrite',s=>s.delete(sessionId));}
export async function clearAllVideos(){await transact('readwrite',s=>s.clear());}
