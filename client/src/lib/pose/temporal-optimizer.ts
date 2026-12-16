/** Causal One-Euro filter for consecutive frames. No velocity clamp or stale
 * point substitution. Reset missing coordinates and discontinuous streams.
 * Not evaluated on sparse benchmark frames. */
import type {Landmark} from './interface';

type State={raw:number;filtered:number;derivative:number;t:number};
const alpha=(cutoff:number,dt:number)=>1/(1+1/(2*Math.PI*cutoff*dt));
export class TemporalOptimizer{
 private states=new Map<number,State[]>();
 constructor(private minCutoff=1.5,private beta=2,private derivativeCutoff=1,private maxGapMs=250){}
 reset(){this.states.clear();}
 optimize(points:Landmark[],timestampMs:number):Landmark[]{
  if(!Number.isFinite(timestampMs))throw Error('Invalid timestamp');
  return points.map((p,i)=>{
   // A Landmark can contain missing coordinates; it is still an object.
   if(![p.x,p.y,p.z,p.visibility].every(Number.isFinite)||p.visibility<.35){
    this.states.delete(i);return {...p};
   }
   const axes=['x','y','z'] as const,old=this.states.get(i);
   const dt=old?(timestampMs-old[0].t)/1000:0;
   if(!old||dt<=0||dt>this.maxGapMs/1000){
    this.states.set(i,axes.map(a=>({raw:p[a],filtered:p[a],derivative:0,t:timestampMs})));return {...p};
   }
   const states=axes.map((a,j)=>{
    const s=old[j],d=alpha(this.derivativeCutoff,dt),derivative=d*(p[a]-s.raw)/dt+(1-d)*s.derivative;
    const a2=alpha(this.minCutoff+this.beta*Math.abs(derivative),dt);
    return {raw:p[a],filtered:a2*p[a]+(1-a2)*s.filtered,derivative,t:timestampMs};
   });
   this.states.set(i,states);
   return {...p,x:states[0].filtered,y:states[1].filtered,z:states[2].filtered};
  });
 }
}
