from collections import OrderedDict
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from .config import CACHE, OUT, N_PLAYERS, RADIUS

PAIRS = np.stack(np.triu_indices(N_PLAYERS,1),axis=1)

def relation_features(x,xy,mask):
    c=len(x)//2;i,j=PAIRS.T
    delta=xy[c,j]-xy[c,i];dist=np.linalg.norm(delta,axis=1)
    dv=x[c,j,10:12]-x[c,i,10:12]
    closing=-(delta*dv).sum(1)/np.maximum(dist,.05)
    features=[dist/5,np.abs(delta[:,0])/5,np.abs(delta[:,1])/5,np.linalg.norm(dv,axis=1)/5,closing/5,
              (x[c,i,2]+x[c,j,2])/10,np.abs(x[c,i,2]-x[c,j,2])/5,
              (x[c,i,3]+x[c,j,3])/10,np.abs(x[c,i,3]-x[c,j,3])/5,
              (x[c,i,13]==x[c,j,13]).astype(float),
              (x[c,i,6:8]*x[c,j,6:8]).sum(1),(x[c,i,8:10]*x[c,j,8:10]).sum(1)]
    validity=[]
    for radius in (5,10):
        for index in (c-radius,c+radius):
            ok=mask[index,i]&mask[index,j]&mask[c,i]&mask[c,j]
            d=np.linalg.norm(xy[index,j]-xy[index,i],axis=1)
            features.append(np.where(ok,(d-dist)/5,0));validity.append(ok.astype(float))
    features+=validity
    return np.clip(np.stack(features,axis=-1),-10,10).astype(np.float32)

class ContactDataset(Dataset):
    def __init__(self,split='train',subset='train',play_names=None,center_stride=1):
        self.split=split
        if play_names is None:
            if split=='train':
                folds=pd.read_csv(OUT/'split_alignment'/'play_folds.csv')
                play_names=folds.loc[folds.split.eq(subset),'game_play'].tolist() if subset!='all' else folds.game_play.tolist()
            else:play_names=[p.stem for p in sorted((CACHE/f'tracking_{split}').glob('*.npz'))]
        self.records={};self.items=[];self.visual=OrderedDict()
        with np.load(CACHE/'tracking_scaler.npz') as z:self.mean=z['mean'];self.std=z['std']
        for play in sorted(play_names):
            with np.load(CACHE/f'tracking_{split}'/f'{play}.npz') as z:self.records[play]={k:z[k] for k in z.files}
            path=CACHE/f'visual_{split}'/play
            assert (path/'complete.json').exists(),f'Incomplete visual cache: {play}'
            self.items.extend((play,k) for k in range(0,len(self.records[play]['target_steps']),center_stride))

    def __len__(self):return len(self.items)

    def get_visual(self,play):
        if play not in self.visual:
            path=CACHE/f'visual_{self.split}'/play
            with np.load(path/'observations.npz') as z:d={k:z[k] for k in z.files}
            d['tokens']=np.load(path/'tokens.npy',mmap_mode='r')
            self.visual[play]=d
            # Observation arrays are small; patch tokens remain memory-mapped.
            # Keeping one entry per play avoids decompressing the same pose archive each batch.
            if len(self.visual)>256:self.visual.popitem(last=False)
        self.visual.move_to_end(play)
        return self.visual[play]

    def __getitem__(self,index):
        play,k=self.items[index];r=self.records[play];v=self.get_visual(play)
        step=int(r['target_steps'][k]);window=np.arange(step-RADIUS,step+RADIUS+1)
        ix=window-int(r['steps'][0]);valid=(ix>=0)&(ix<len(r['steps']));ix=np.clip(ix,0,len(r['steps'])-1)
        raw=r['x'][ix].copy();mask=r['mask'][ix]&valid[:,None];xy=r['xy'][ix].copy()
        raw[~mask]=0;xy[~mask]=0
        rel=relation_features(raw,xy,mask)
        x=np.clip((raw-self.mean)/self.std,-10,10);x[~mask]=0
        j=window-int(v['steps'][0]);vvalid=(j>=0)&(j<len(v['steps']));j=np.clip(j,0,len(v['steps'])-1)
        tokens=np.array(v['tokens'][j],dtype=np.float32)
        vm=v['video_mask'][j]&vvalid[:,None]
        tokens[~vm]=0
        geom=v['geometry'][j].astype(np.float32);geom[~vm]=0
        pose=v['pose'][j].astype(np.float32);pose[~vm]=0
        pm=v['pose_mask'][j]&vm[:,:,None]
        # A low-confidence keypoint contributes no arbitrary coordinate values.
        pose[:,:,:,:,:2]*=pose[:,:,:,:,2:3]>.15
        i1,i2=PAIRS.T
        out={'tracking':x.astype(np.float32),'track_mask':mask,'tokens':tokens,'video_mask':vm,
             'geometry':geom,'pose':pose,'pose_mask':pm,'relative':rel,
             'pp_y':r['pp_y'][k,i1,i2],'pp_mask':r['pp_mask'][k,i1,i2],
             'pg_y':r['pg_y'][k],'pg_mask':r['pg_mask'][k],
             'item_index':np.int64(index)}
        return {key:torch.from_numpy(value) if isinstance(value,np.ndarray) else torch.tensor(value) for key,value in out.items()}
