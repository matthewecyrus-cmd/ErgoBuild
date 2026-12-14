/**
 * SessionContext — ErgoKit
 * Manages active recording session, snapshot history, and persisted session records.
 */
import { createContext, useContext, useState, useRef, useCallback, useEffect } from 'react';
import { toast } from 'sonner';
import type { ErgoSnapshot, SessionRecord, TaskProfile } from '@/lib/ergo-engine';
import { summarizeSession, DEFAULT_TASK_PROFILE } from '@/lib/ergo-engine';
import { deleteVideo, clearAllVideos } from '@/lib/video-store';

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

  const startTimeRef = useRef<number>(0);
  const recordingRef = useRef(false);
  const snapshotsRef = useRef<ErgoSnapshot[]>([]);
  const lastPoseTime = useRef(-Infinity);
  const persistedIdsRef = useRef(new Set(sessions.map(s => s.id)));
  const pendingDeleteRef = useRef(new Set<string>());
  const clearVideosPendingRef = useRef(false);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  // Throttle snapshot storage to every 2 seconds
  const lastSnapshotTime = useRef<number>(0);

  // Persist sessions. A failed write (e.g. localStorage quota exceeded) must NOT
  // be swallowed — the assessor would believe an assessment was saved when it was
  // not. Surface it so they can act (export/delete older sessions).
  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(sessions));
      // Only discard footage after the corresponding metadata deletion has
      // actually persisted. Includes sessions evicted by the retention limit.
      const nextIds = new Set(sessions.map(s => s.id));
      for (const id of Array.from(persistedIdsRef.current)) if (!nextIds.has(id)) pendingDeleteRef.current.add(id);
      persistedIdsRef.current = nextIds;
      const onDeleteError = (err: unknown) => {
        console.error('[ErgoKit] Failed to delete stored video:', err);
        toast.error('Video deletion failed', { description: 'Some footage may remain in local storage. Retry deletion or clear all assessments.' });
      };
      if (clearVideosPendingRef.current && nextIds.size === 0) {
        clearAllVideos().then(() => { clearVideosPendingRef.current = false; pendingDeleteRef.current.clear(); }).catch(onDeleteError);
      } else {
        for (const id of Array.from(pendingDeleteRef.current)) {
          if (nextIds.has(id)) { pendingDeleteRef.current.delete(id); continue; }
          deleteVideo(id).then(() => pendingDeleteRef.current.delete(id)).catch(onDeleteError);
        }
      }
    } catch (err) {
      console.error('[ErgoKit] Failed to save sessions to local storage:', err);
      toast.error('Could not save assessments', {
        description: 'Local storage may be full. Export or delete older assessments, then try again — recent data may not be saved.',
        duration: 10000,
      });
    }
  }, [sessions]);

  const startRecording = useCallback(() => {
    if (recordingRef.current) return;
    recordingRef.current = true;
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
  }, []);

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
    const record = summarizeSession(snaps, taskProfile, Math.floor(elapsed / 1000), 'camera', {
      attemptedSamples: Math.max(snaps.length, Math.ceil(elapsed / 2000)),
    });
    setSessions(prev => [record, ...prev].slice(0, 100));
    return record;
  }, [taskProfile]);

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
    clearVideosPendingRef.current = true;
    setSessions([]);
  }, []);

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
