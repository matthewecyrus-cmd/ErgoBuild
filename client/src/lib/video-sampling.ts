/** Fixed-rate source-time sampling. Sample the middle of each time bucket. */
export const SAMPLE_RATE = 3;
export function sampleCount(duration: number, rate = SAMPLE_RATE): number {
  return Number.isFinite(duration) && duration > 0 && Number.isFinite(rate) && rate > 0 ? Math.ceil(duration * rate - 1e-8) : 0;
}
export function sampleTime(index: number, duration: number, rate = SAMPLE_RATE): number {
  if (!Number.isInteger(index) || index < 0 || index >= sampleCount(duration, rate)) throw new RangeError('Invalid sample index');
  return (index / rate + Math.min(duration, (index + 1) / rate)) / 2;
}
/** Resolve only once the requested video position is decoded. Never score a stale frame after a timeout. */
export function seekDecodedFrame(video: HTMLVideoElement, time: number): Promise<void> {
  return new Promise((resolve, reject) => {
    const cleanup = () => { clearTimeout(timer); video.removeEventListener('seeked', ready); video.removeEventListener('loadeddata', ready); video.removeEventListener('error', fail); };
    const ready = () => {
      if (video.seeking || video.readyState < 2 || Math.abs(video.currentTime - time) > 0.05) return;
      cleanup(); resolve();
    };
    const fail = () => { cleanup(); reject(new Error('Could not decode source frame at ' + time.toFixed(3) + ' s')); };
    const timer = setTimeout(fail, 8000);
    video.addEventListener('seeked', ready); video.addEventListener('loadeddata', ready); video.addEventListener('error', fail);
    try { if (Math.abs(video.currentTime - time) > 0.001) video.currentTime = time; ready(); }
    catch { fail(); }
  });
}
