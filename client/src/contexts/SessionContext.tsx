/**
 * SessionContext — ErgoKit
 * Manages active recording session, snapshot history, and persisted session records.
 */
import { createContext, useContext, useState, useRef, useCallback, useEffect } from 'react';
import { toast } from 'sonner';
import type { ErgoSnapshot, SessionRecord, TaskProfile } from '@/lib/ergo-engine';
import { summarizeSession, DEFAULT_TASK_PROFILE } from '@/lib/ergo-engine';
import {loadSessions,saveSessions} from '@/lib/session-store';
import { deleteVideo } from '@/lib/video-store';

const STORAGE_KEY = 'ergokit_sessions_v2';

interface SessionContextValue {
  // Active session
  isRecording: boolean;
  sessionDuration: number; // seconds
  currentSnapshots: ErgoSnapshot[];
  taskProfile: TaskProfile;
  setTaskProfile: (p: TaskProfile) => void;
  startRecording: () => void;
  stopRecording: () => SessionRecord | null;
  pushSnapshot: (snap: ErgoSnapshot) => void;

  // Saved sessions
  sessions: SessionRecord[];
  addSession: (record: SessionRecord) => void;
  deleteSession: (id: string) => void;
  clearAllSessions: () => void;
}

export const SessionContext = createContext<SessionContextValue | null>(null);

export function SessionProvider({ children }: { children: React.ReactNode }) {
  const [isRecording, setIsRecording] = useState(false);
  const [sessionDuration, setSessionDuration] = useState(0);
  const [currentSnapshots, setCurrentSnapshots] = useState<ErgoSnapshot[]>([]);
  const [taskProfile, setTaskProfile] = useState<TaskProfile>(DEFAULT_TASK_PROFILE);
  const [sessions, setSessions] = useState<SessionRecord[]>(() => {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return [];
      const parsed: SessionRecord[] = JSON.parse(raw);
      // Migration: backfill fields added after initial release so old stored sessions
      // don't crash the report UI or PDF export.
      return parsed.map(s => ({
        ...s,
        clampedFrames:    (s as any).clampedFrames    ?? 0,
        sustainedPeakRula: typeof s.sustainedPeakRula === 'number' && s.sustainedPeakRula > 0 ? s.sustainedPeakRula : null,
        sustainedPeakReba: typeof s.sustainedPeakReba === 'number' && s.sustainedPeakReba > 0 ? s.sustainedPeakReba : null,
      }));
    } catch { return []; }
  });

  const [storageReady,setStorageReady]=useState(false);
  const storageMode=useRef<'idb'|'legacy'>('idb');
  const writeQueue=useRef<Promise<void>>(Promise.resolve());
  const recordedTaskRef=useRef<TaskProfile>(DEFAULT_TASK_PROFILE);
  const startTimeRef = useRef<number>(0);
  const recordingRef = useRef(false);
  const snapshotsRef = useRef<ErgoSnapshot[]>([]);
  const lastPoseTime = useRef(-Infinity);
  const persistedIdsRef = useRef(new Set(sessions.map(s => s.id)));
  const pendingDeleteRef = useRef(new Set<string>());
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  // Throttle snapshot storage to every 2 seconds
  const lastSnapshotTime = useRef<number>(0);

  // Load the authoritative store before exposing actions. Migrate the old
  // localStorage value only when IDB is empty, and remove it only after commit.
  useEffect(()=>{
    let active=true;
    loadSessions().then(records=>{
      if(!active)return;
      if(records!==undefined){
        if(!Array.isArray(records))throw Error('Invalid assessment database');
        persistedIdsRef.current=new Set(records.map(s=>s.id));setSessions(records);
      }
    }).catch(error=>{
      if(!active)return;
      storageMode.current='legacy';
      console.error('[ErgoKit] Assessment storage unavailable',error);
      toast.error('IndexedDB unavailable — using limited local storage',{description:'Previously saved IndexedDB assessments may be unavailable in this browser. Export important assessments.'});
    }).finally(()=>{if(active)setStorageReady(true);});
    return ()=>{active=false;};
  },[]);
  useEffect(()=>{
    if(!storageReady)return;
    // Serialize writes so an older transaction cannot overwrite newer records.
    writeQueue.current=writeQueue.current.catch(()=>{}).then(async()=>{
      try{
        if(storageMode.current==='idb'){
          await saveSessions(sessions);
          try{localStorage.removeItem(STORAGE_KEY);}catch{}
        }else localStorage.setItem(STORAGE_KEY,JSON.stringify(sessions));
        const nextIds=new Set(sessions.map(s=>s.id));
        for(const id of Array.from(persistedIdsRef.current))if(!nextIds.has(id))pendingDeleteRef.current.add(id);
        persistedIdsRef.current=nextIds;
        const onDeleteError=(error:unknown)=>{console.error('[ErgoKit] Video deletion failed',error);toast.error('Video deletion failed',{description:'Retry deletion or clear stored assessments.'});};
        // Delete only videos whose metadata was successfully committed as removed.
        for(const id of Array.from(pendingDeleteRef.current)){
          if(nextIds.has(id)){pendingDeleteRef.current.delete(id);continue;}
          try{await deleteVideo(id);pendingDeleteRef.current.delete(id);}catch(error){onDeleteError(error);}
        }
      }catch(error){
        console.error('[ErgoKit] Assessment save failed',error);
        toast.error('Assessment save failed',{description:'Export the report and QA data before closing this window. Check storage permissions and available space.',duration:10000});
      }
    });
  },[sessions,storageReady]);

  const startRecording = useCallback(() => {
    if (recordingRef.current) return;
    recordingRef.current = true;
    recordedTaskRef.current=JSON.parse(JSON.stringify(taskProfile));
    snapshotsRef.current = [];
    lastPoseTime.current = -Infinity;
    setCurrentSnapshots([]);
    setSessionDuration(0);
    startTimeRef.current = Date.now();
    lastSnapshotTime.current = 0;
    setIsRecording(true);
    timerRef.current = setInterval(() => {
      setSessionDuration(Math.floor((Date.now() - startTimeRef.current) / 1000));
    }, 1000);
  }, [taskProfile]);

  const stopRecording = useCallback((): SessionRecord | null => {
    if (!recordingRef.current) return null;
    recordingRef.current = false;
    setIsRecording(false);
    if (timerRef.current) clearInterval(timerRef.current);
    timerRef.current = null;
    const elapsed = Date.now() - startTimeRef.current;
    const snaps = snapshotsRef.current;
    if (!snaps.length) {
      toast.warning('No valid samples recorded');
      return null;
    }
    // Compute synchronously, outside React state updater callbacks (which may
    // run later or more than once in StrictMode).
    const record = summarizeSession(snaps, recordedTaskRef.current, Math.floor(elapsed / 1000), 'camera', {
      attemptedSamples: Math.max(snaps.length, Math.ceil(elapsed / 2000)),
    });
    setSessions(prev => [record, ...prev].slice(0, 100));
    return record;
  }, []);

  const pushSnapshot = useCallback((snap: ErgoSnapshot) => {
    if (!recordingRef.current) return;
    const now = Date.now();
    // Require a fresh, unique measurement after recording started.
    if (snap.timestamp < startTimeRef.current || now - snap.timestamp > 500 || snap.timestamp <= lastPoseTime.current) return;
    if (now - lastSnapshotTime.current < 2000) return;
    lastSnapshotTime.current = now;
    lastPoseTime.current = snap.timestamp;
    // Keep the complete session: truncation previously erased early peaks.
    snapshotsRef.current.push(snap);
    setCurrentSnapshots([...snapshotsRef.current]);
  }, []);

  useEffect(() => () => { if (timerRef.current) clearInterval(timerRef.current); }, []);

  const addSession = useCallback((record: SessionRecord) => {
    setSessions(prev => [record, ...prev].slice(0, 100));
  }, []);

  const deleteSession = useCallback((id: string) => {
    setSessions(prev => prev.filter(s => s.id !== id));
    pendingDeleteRef.current.add(id);
  }, []);

  const clearAllSessions = useCallback(() => {
    setSessions([]);
  }, []);

  if(!storageReady)return <div className="p-6 text-sm">Opening local assessment storage…</div>;
  return (
    <SessionContext.Provider value={{
      isRecording, sessionDuration, currentSnapshots, taskProfile,
      setTaskProfile, startRecording, stopRecording, pushSnapshot,
      sessions, addSession, deleteSession, clearAllSessions,
    }}>
      {children}
    </SessionContext.Provider>
  );
}

export function useSession() {
  const ctx = useContext(SessionContext);
  if (!ctx) throw new Error('useSession must be used within SessionProvider');
  return ctx;
}
