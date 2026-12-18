// Experimental offline postprocessor. Supply one 10 Hz trial and frozen tree estimates.
// Never use across a cut, person change or camera change.
const keys='leftElbow rightElbow leftKnee rightKnee leftUpper rightUpper leftElevation rightElevation trunkPitch trunkSide'.split(' ');
const sources='motion_learned_smooth video_raw full_base full_planar full_hybrid motion_raw_rtm learned_anchor heavy_base rtmw3d_posecrop_pinhole'.split(' ');
const clamp=(x,l,h)=>Math.min(h,Math.max(l,x));
const finite=Number.isFinite;
function linear(x,w,b,relu) {
  const y=Float64Array.from(b);
  for(let i=0;i<x.length;i++){
    const a=x[i]; if(a===0)continue;
    for(let j=0,k=i*y.length;j<y.length;j++)y[j]+=a*w[k+j];
  }
  if(relu)for(let j=0;j<y.length;j++)y[j]=Math.max(0,y[j]);
  return y;
}
export function createBlend(weights){
  const dims=[510,510,10,10,...Array(3).fill([510*192,192,192*96,96,96*10,10]).flat()];
  if(!(weights instanceof Float32Array)||weights.length!==dims.reduce((a,b)=>a+b)||!weights.every(finite))
    throw new Error('Invalid temporal model');
  let offset=0;
  const [mu,sd,center,scale,...p]=dims.map(n=>weights.subarray(offset,offset+=n));
  if(sd.some(v=>v<=0))throw new Error('Invalid scales');
  function predict(x){
    for(let j=0;j<x.length;j++)x[j]=finite(x[j])?clamp((Math.fround(x[j])-mu[j])/sd[j],-4,4):0;
    const y=Float64Array.from(center);
    for(let i=0;i<18;i+=6){
      let a=linear(x,p[i],p[i+1],true);
      a=linear(a,p[i+2],p[i+3],true);
      a=linear(a,p[i+4],p[i+5],false);
      for(let j=0;j<10;j++)y[j]+=scale[j]*a[j]/3;
    }
    return y;
  }
  return function blend(rows,expanded){
    const n=rows.length;
    if(!n)return {};
    const first=rows[0];
    if(new Set(rows.map(r=>r.id)).size!==n||rows.some((r,i)=>!r.id||r.camera!==first.camera||r.subject!==first.subject||r.task!==first.task||!finite(r.sourceTime)||Math.abs(r.sourceTime-first.sourceTime-i/10)>1e-5))
      throw new Error('Expected one contiguous trial');
    const v=rows.map(r=>sources.flatMap(s=>keys.map(k=>r.candidates[s]?.[k]??NaN)));
    const mask=v.map(a=>a.map(finite));
    const ok=rows.map(()=>Array(10).fill(false));
    for(let j=0;j<90;j++){
      let prev=-1;
      for(let i=0;i<n;i++)if(mask[i][j]){
        if(prev>=0&&i-prev<=20)for(let k=prev+1;k<i;k++)
          v[k][j]=v[prev][j]+(v[i][j]-v[prev][j])*(k-prev)/(i-prev);
        prev=i;
      }
    }
    for(let j=0;j<10;j++){
      let prev=-1;
      for(let i=0;i<n;i++)if([0,1,2,4,5,6,7,8].some(s=>mask[i][10*s+j])){
        ok[i][j]=true;
        if(prev>=0)for(let k=Math.max(prev+1,i-10);k<=Math.min(i-1,prev+10);k++)ok[k][j]=true;
        prev=i;
      }
    }
    const med=v[0].slice(0,40).map((_,j)=>{
      const a=v.map(t=>t[j]).filter(finite).sort((a,b)=>a-b);
      return (a[Math.floor(a.length/2)]+a[Math.floor((a.length-1)/2)])/2;
    });
    const net=v.map((a,i)=>{
      const x=a.concat(mask[i].slice(0,60).map(Number));
      for(const d of [2,5,10,20]){
        const l=v[Math.max(0,i-d)],r=v[Math.min(n-1,i+d)];
        for(let j=0;j<40;j++)x.push((l[j]+r[j])/2);
        for(let j=0;j<40;j++)x.push(r[j]-l[j]);
      }
      return predict(x.concat(med));
    });
    const base=rows.map(r=>keys.map(k=>expanded[r.id]?.[k]));
    const result=Object.create(null);
    rows.forEach((r,i)=>{
      const a=result[r.id]={};
      keys.forEach((k,j)=>{
        const value=base[i][j];if(!finite(value))return;
        if(j===3){a[k]=value;return;}
        let total=value,den=1;
        if(j!==2)for(const dir of [-1,1]){
          let pos=i;
          for(let d=1;d<=4;d++){
            if(finite(base[pos+dir]?.[j]))pos+=dir;
            const w=Math.exp(-d*d/2);total+=w*base[pos][j];den+=w;
          }
        }
        let y=[.08,.24,.36,.24,.08].reduce((s,w,t)=>s+w*net[clamp(i+t-2,0,n-1)][j],0);
        if(j<4||j===6||j===7)y=clamp(y,0,180);
        a[k]=.65*total/den+.35*(ok[i][j]?y:value);
      });
    });
    return result;
  };
}
