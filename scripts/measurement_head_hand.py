"""Fixed lightweight landmark geometry. Diagnostic proxies, not certified anatomical DOFs.
Input MediaPipe world xyz (N,33,3), no camera calibration or depth correction.
No assumption that hand landmarks give absolute forearm rotation.
"""
import numpy as np
FIELDS={'neckPitch':'Cervical_Flexion_Extension','neckYaw':'Cervical_Internal_External_Rotation','neckRoll':'Cervical_Lateral_Bending',
    'leftWristFlexion':'Left_Wrist_Flexion_Extension','rightWristFlexion':'Right_Wrist_Flexion_Extension',
    'leftWristDeviation':'Left_Wrist_Radial_Ulnar_Deviation','rightWristDeviation':'Right_Wrist_Radial_Ulnar_Deviation'}
REQUIRED={'neckPitch':[0,7,8,11,12,23,24],'neckYaw':[0,7,8,11,12,23,24],'neckRoll':[7,8,11,12,23,24],
    'leftWristFlexion':[13,15,17,19],'leftWristDeviation':[13,15,17,19],'rightWristFlexion':[14,16,18,20],'rightWristDeviation':[14,16,18,20]}
def unit(v):
    n=np.linalg.norm(v,axis=-1,keepdims=True)
    return np.divide(v,n,out=np.full_like(v,np.nan,dtype=float),where=n>1e-8)
def dot(a,b):return np.sum(a*b,axis=-1)
def orth(v,n):return unit(v-dot(v,n)[...,None]*n)
def projected_angle(a,b):
    """Angle from positive b toward a; null for vanishing projection."""
    return np.where(np.hypot(a,b)>.15,np.degrees(np.arctan2(a,b)),np.nan)
def measure(p):
    p=np.asarray(p,dtype=float)
    if p.ndim!=3 or p.shape[1:]!=(33,3):raise ValueError('expected N x 33 x 3 world coordinates')
    shoulders=(p[:,11]+p[:,12])/2;hips=(p[:,23]+p[:,24])/2
    side=unit(p[:,12]-p[:,11]);up=orth(shoulders-hips,side);forward=unit(np.cross(up,side))
    hr=unit(p[:,8]-p[:,7]);hf=orth(p[:,0]-(p[:,8]+p[:,7])/2,hr)
    result={'neckPitch':projected_angle(dot(hf,up),dot(hf,forward)),
         'neckYaw':projected_angle(dot(hf,side),dot(hf,forward)),
         'neckRoll':projected_angle(dot(hr,up),dot(hr,side))}
    for s,e,w,pinky,index in [('left',13,15,17,19),('right',14,16,18,20)]:
        fore=unit(p[:,w]-p[:,e]);long=unit((p[:,pinky]+p[:,index])/2-p[:,w]);lateral=orth(p[:,index]-p[:,pinky],long)
        normal=unit(np.cross(long,lateral))
        result[s+'WristFlexion']=projected_angle(dot(fore,normal),dot(fore,long))
        result[s+'WristDeviation']=projected_angle(dot(fore,lateral),dot(fore,long))
    return result
def visible_mask(conf,key,threshold):
    # Require both archived confidence channels for every required point.
    x=np.asarray(conf)[:,REQUIRED[key],:]
    return np.all(np.isfinite(x)&(x>=threshold),axis=(1,2))
