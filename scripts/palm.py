"""Frame-local 2D features with temporal context confined to one camera trial."""
import numpy as np,json,runpy
from pathlib import Path
from spatial import local,norm,unit,angles,dot,stats
here=Path(__file__).resolve().parent
api=runpy.run_path(str(here/'bilateral.py'))
keys=api['keys']
def geom(raw,other,side):
    # Correct scale once per trial, retaining apparent segment-length changes.
    q=raw[:,[j^side for j in range(8)]].astype(float)
    hand=raw[:,8+side*21:29+side*21].astype(float)
    hip=(q[:,6,:2]+q[:,7,:2])/2
    length=norm(q[:,:2,:2].mean(1)-hip)
    scale=max(stats(length,90)[0],1)
    xy=(q[:,:,:2]-hip[:,None])/scale
    palm=(hand[:,:,:2]-hip[:,None])/scale
    anchor=local(xy,.6)
    sh,osh,el,oel,wr,owr,h,oh=anchor.transpose(1,0,2)
    trunk=(sh+osh)/2
    u=el-sh;f=wr-el
    kn=palm[:,[5,9,13,17]].mean(1)
    hdir=kn-palm[:,0]
    reach=wr-sh
    vectors=[u,f,reach,sh-osh,h-oh,trunk,sh-h,el-h,wr-h,el-osh,wr-osh,wr-owr,el-oel,owr-osh,oel-osh,owr-oel,kn-el,kn-sh,hdir,palm[:,5]-palm[:,17],wr-palm[:,0],palm[:,4]-palm[:,9]]
    feat=[q[:,:,2],hand[:,[0,4,5,9,13,17],2]]
    for v in vectors:
        feat.extend([v,norm(v)])
    for a,b in [(u,f),(u,-trunk),(f,-trunk),(f,hdir),(u,kn-el),(u,sh-osh),(u,reach),(reach,-trunk),(trunk,sh-osh),(trunk,h-oh),(u,oel-osh),(f,owr-oel)]:
        feat.extend([angles(a,b),dot(unit(a),unit(b)),unit(a)[:,0]*unit(b)[:,1]-unit(a)[:,1]*unit(b)[:,0]])
    for v in (u,f,reach,sh-osh,trunk,hdir):
        l=norm(v);r=l/np.maximum(stats(l,96),.01)
        feat.extend([r,np.sqrt(np.maximum(0,1-r*r))])
    # Detector disagreement relative to shoulder and torso, measured in scaled pixels.
    mp=np.ma.mean(np.ma.masked_invalid(other[:,:,[j^side for j in range(8)],:2]),axis=1).filled(np.nan)
    feat.append(((mp-q[:,:,:2])/scale).reshape(len(q),-1))
    return np.column_stack(feat)
def inputs(raw,other,side,x):
    g=local(geom(raw,other,side),.65)
    context=[g]
    for h in [2,6]:
        lo,hi=[g[np.clip(np.arange(len(g))+k,0,len(g)-1)] for k in (-h,h)]
        context.extend([hi-lo,(hi+lo)/2-g])
    return np.column_stack([*context,x[:,:180],x[:,920:1010],x[:,-1]]).astype('f')
def prepare():
    Path('palmdata').mkdir(exist_ok=True)
    d=json.load(open('features/index.json'))
    assert len(d)==192
    for sub,side,file in d:
        name=Path(file).stem.rsplit('-',1)[0]
        a=np.load('arms/'+name+'.npz');b=np.load('tracks/'+name+'.npz')
        data=np.load(file)
        assert np.array_equal(a['frames'],b['frames'])
        assert list(data['ids'])==[name+'-'+str(i) for i in a['frames']]
        x=inputs(a['tracks'],b['tracks'],side,data['x'])
        np.save('palmdata/'+Path(file).stem+'.npy',x)
def load():
    for sub,side,file in json.load(open('features/index.json')):
        data=np.load(file)
        yield sub,side,np.load('palmdata/'+Path(file).stem+'.npy'),data['labels'][:,[0,4]],data['ids']
if __name__=='__main__':prepare()
