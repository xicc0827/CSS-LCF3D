import numpy as np

def rotation(a):
    c,s=np.cos(a),np.sin(a)
    return np.array([[c,-s],[s,c]])
def feature(box,cloud):
    ctr=box[:3].copy();ctr[2]+=box[5]/2
    rad=np.linalg.norm(box[3:5]/2+.45)
    keep=(abs(cloud[:,0]-ctr[0])<rad)&(abs(cloud[:,1]-ctr[1])<rad)&(abs(cloud[:,2]-ctr[2])<box[5]/2+.45)
    xyz=cloud[keep,:3]-ctr
    xyz[:,:2]=xyz[:,:2]@rotation(box[6])
    xyz=xyz[(abs(xyz)<box[3:6]/2+.45).all(1)]
    ray=ctr[:2]@rotation(box[6])
    result=[*box[3:6],ctr[2],np.linalg.norm(ray),*(ray/max(np.linalg.norm(ray),1)),np.log1p(len(xyz))]
    for sub in [xyz,xyz[(abs(xyz)<box[3:6]/2+.06).all(1)],xyz[xyz[:,2]>-box[5]*.3]]:
        result.extend(np.quantile(sub,[.03,.15,.5,.85,.97],axis=0).ravel() if len(sub) else np.zeros(15))
        result.append(np.log1p(len(sub)))
    return result

