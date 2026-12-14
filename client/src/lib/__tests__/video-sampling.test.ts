import { describe, it, expect } from 'vitest';
import { sampleCount, sampleTime } from '../video-sampling';
describe('source-time grid', () => {
  it('schedules exactly 18 independent frames for six seconds', () => {
    expect(sampleCount(6)).toBe(18);
    expect(sampleTime(0,6)).toBeCloseTo(1/6);
    expect(sampleTime(17,6)).toBeCloseTo(35/6);
  });
  it('includes the final partial bucket without seeking to the end', () => {
    expect(sampleCount(0.4)).toBe(2);
    expect(sampleTime(1,0.4)).toBeLessThan(0.4);
    expect(sampleCount(NaN)).toBe(0);
    expect(sampleCount(0)).toBe(0);
    expect(() => sampleTime(2,0.4)).toThrow();
  });
});
