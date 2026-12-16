/** Offline monocular motion reconstruction. Input times are seconds.
 * Local robust regression operates on continuous, observed angle trajectories.
 * Sparse 3D anchors correct the high-rate tracker via bounded interpolation
 * of the angular residual, not interpolation of poses across a motion gap. */
export type Angles=Record<string,number>;
export interface MotionFrame {t:number;angles:Angles;anchor?:Angles}
export const ANGLE_KEYS=['leftElbow','rightElbow','leftKnee','rightKnee','leftUpper','rightUpper','leftElevation','rightElevation','trunkPitch','trunkSide'] as const;
const wrap=(x:number)=>((x+180)%360+360)%360-180;
const unsigned=(k:string)=>/(Elbow|Knee|Elevation)$/.test(k);
const finite=(x:unknown):x is number=>typeof x==='number'&&Number.isFinite(x);
const normalize=(x:number,k:string)=>unsigned(k)?Math.max(0,Math.min(180,x)):wrap(x);
const diff=(x:number,y:number,k:string)=>unsigned(k)?x-y:wrap(x-y);
function assertTimeline(rows:MotionFrame[]){
 for(let i=0;i<rows.length;i++)if(!finite(rows[i].t)||(i>0&&rows[i].t<=rows[i-1].t))throw Error('Timeline must be finite and strictly increasing');
}
/** Robust local linear smoother, symmetric in time; no estimate invented
 * for a missing center observation. A fixed radius preserves fast motion
 * better than trial-wide averages. Fit in locally unwrapped coordinates. */
export function smoothMotion(rows:MotionFrame[],radius=.25):Angles[]{
 assertTimeline(rows);
 if(!finite(radius)||radius<=0)throw Error('Invalid smoothing radius');
 return rows.map((r,i)=>{
  const out:Angles={};
  for(const k of ANGLE_KEYS){
   const y=r.angles[k];if(!finite(y))continue;
   const samples:{x:number;y:number;w:number}[]=[];
   const add=(j:number)=>{
    const dt=rows[j].t-r.t,v=rows[j].angles[k];
    if(finite(v)){
     const u=Math.abs(dt)/radius;
     if(u<1)samples.push({x:dt,y:diff(v,y,k),w:Math.pow(1-u*u*u,3)});
    }
   };
   add(i);
   for(let j=i-1;j>=0&&r.t-rows[j].t<radius&&rows[j+1].t-rows[j].t<=.25;j--)add(j);
   for(let j=i+1;j<rows.length&&rows[j].t-r.t<radius&&rows[j].t-rows[j-1].t<=.25;j++)add(j);
   if(samples.length<3){out[k]=y;continue;}
   let intercept=0,slope=0;
   for(let pass=0;pass<3;pass++){
    let sw=0,sx=0,sy=0,sxx=0,sxy=0;
    for(const p of samples){
     const w=p.w*(pass===0?1:Math.min(1,8/Math.max(1e-9,Math.abs(p.y-intercept-slope*p.x))));
     sw+=w;sx+=w*p.x;sy+=w*p.y;sxx+=w*p.x*p.x;sxy+=w*p.x*p.y;
    }
    const det=sw*sxx-sx*sx;
    if(det<1e-12){intercept=0;break;}
    intercept=(sy*sxx-sx*sxy)/det;slope=(sw*sxy-sx*sy)/det;
   }
   out[k]=normalize(y+intercept,k);
  }
  return out;
 });
}
/** Reconstruct motion using periodic independent 3D estimates. At anchors
 * use the actual anchor measurement. Between valid anchors interpolate the
 * tracker-to-anchor residual while retaining the tracker motion. No correction
 * extrapolation across missing anchors or discontinuous time. */
export function reconstructMotion(rows:MotionFrame[],maxAnchorGap=1.25):Angles[]{
 assertTimeline(rows);
 if(!finite(maxAnchorGap)||maxAnchorGap<=0)throw Error('Invalid anchor gap');
 const out=rows.map(r=>({...r.angles}));
 // Partition on capture discontinuities. Each joint has its own anchor support.
 let start=0;
 while(start<rows.length){
  let end=start+1;while(end<rows.length&&rows[end].t-rows[end-1].t<=.25)end++;
  for(const k of ANGLE_KEYS){
   const anchors:{i:number;delta:number}[]=[];
   for(let i=start;i<end;i++){
    const a=rows[i].anchor?.[k],b=rows[i].angles[k];
    if(finite(a)){out[i][k]=normalize(a,k);if(finite(b))anchors.push({i,delta:diff(a,b,k)});}
   }
   for(let n=1;n<anchors.length;n++){
    const a=anchors[n-1],b=anchors[n],gap=rows[b.i].t-rows[a.i].t;
    if(gap>maxAnchorGap)continue;
    const d=unsigned(k)?b.delta-a.delta:wrap(b.delta-a.delta);
    for(let i=a.i+1;i<b.i;i++){
     const x=rows[i].angles[k];if(!finite(x)||finite(rows[i].anchor?.[k]))continue;
     const w=(rows[i].t-rows[a.i].t)/gap;
     out[i][k]=normalize(x+a.delta+w*d,k);
    }
   }
  }
  start=end;
 }
 return out;
}
