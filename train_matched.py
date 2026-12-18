"""Train a bounded car-center residual on matched training detections only."""
import argparse
import json
from pathlib import Path
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F

class MatchedCenter(nn.Module):
    def __init__(self,x):
        super().__init__()
        self.register_buffer('mean',x.mean(0))
        self.register_buffer('scale',x.std(0).clamp_min(.01))
        self.net=nn.Sequential(nn.Linear(x.shape[1],96),nn.LayerNorm(96),nn.ReLU(),
                               nn.Linear(96,64),nn.ReLU(),nn.Linear(64,3))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,x):
        return .5*self.net(((x-self.mean)/self.scale).clamp(-8,8)).tanh()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--calibrated',action='store_true')
    parser.add_argument('--long-ablation',action='store_true')
    args=parser.parse_args()
    calibrated=args.calibrated or args.long_ablation
    train=np.load('matched_train_features.npz')
    val=np.load('matched_val_features.npz')
    keys=json.loads(Path('matched_val_keys.json').read_text())
    torch.set_num_threads(2)
    x,y,v=map(torch.from_numpy,(train['x'],train['target'],val['x']))
    if calibrated:
        frame_ids=np.asarray([int(fid) for fid,_ in json.loads(Path('matched_train_keys.json').read_text())])
        hold=torch.from_numpy(frame_ids % 5 == 0)
        train_x,train_y=x[~hold],y[~hold]
    else:
        train_x,train_y=x,y
    for seed in (804,805,806):
        torch.manual_seed(seed)
        model=MatchedCenter(train_x)
        opt=torch.optim.AdamW(model.parameters(),lr=.001)
        rng=torch.Generator().manual_seed(42)
        for step in range(3933 if calibrated and not args.long_ablation else 7866):
            idx=torch.randint(len(train_x),(32,),generator=rng)
            loss=F.smooth_l1_loss(model(train_x[idx]),train_y[idx],beta=.1)
            opt.zero_grad();loss.backward();opt.step()
        prefix='matched_center'
        if calibrated:
            # Fit a per-axis attenuation on unseen training frames, allowing identity.
            with torch.no_grad():
                proposed=model(x[hold])
                scale=((proposed*y[hold]).sum(0)/proposed.square().sum(0).clamp_min(1e-8)).clamp(0,1)
            prefix='long_center' if args.long_ablation else 'calibrated_center'
            Path(f'{prefix}_s{seed}_scale.json').write_text(json.dumps(scale.tolist()))
        else:
            scale=torch.ones(3)
        with torch.no_grad(): delta=(scale*model(v)).numpy()
        boxes=val['boxes'].copy()
        c,s=np.cos(boxes[:,6]),np.sin(boxes[:,6])
        boxes[:,0]+=delta[:,0]*c-delta[:,1]*s
        boxes[:,1]+=delta[:,0]*s+delta[:,1]*c
        boxes[:,2]+=delta[:,2]
        assert np.isfinite(boxes).all()
        result={}
        for (fid,idx),b in zip(keys,boxes):
            result.setdefault(fid,{})[idx]=b.tolist()
        Path(f'{prefix}_s{seed}.json').write_text(json.dumps(result))
        torch.save(model.state_dict(),f'{prefix}_s{seed}.pth')
        print(seed,len(x),len(v),flush=True)
if __name__=='__main__':main()
