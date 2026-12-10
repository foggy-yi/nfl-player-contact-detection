"""Frozen RTMO pose and DINOv2 spatial tokens with explicit identity masks."""
import json,time,os
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from .config import DATA, CACHE, OUT, WEIGHTS, VIEWS, N_PLAYERS, folders

class Extractor:
    def __init__(self):
        import timm
        from timm.models.vision_transformer import checkpoint_filter_fn
        from rtmlib import RTMO
        import onnxruntime as ort
        # Torch loads the CUDA/cuDNN DLLs needed by ORT in the selected environment.
        if hasattr(ort,'preload_dlls'): ort.preload_dlls()
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        onnx=sorted(WEIGHTS.rglob('*.onnx'))
        assert len(onnx)==1, onnx
        self.pose=RTMO(str(onnx[0]),model_input_size=(640,640),score_thr=.25,
                       backend='onnxruntime',device=self.device)
        self.providers=self.pose.session.get_providers()
        if self.device=='cuda': assert 'CUDAExecutionProvider' in self.providers, self.providers
        self.dino=timm.create_model('vit_small_patch14_dinov2.lvd142m',pretrained=False,img_size=224)
        state=torch.load(WEIGHTS/'dinov2_vits14_pretrain.pth',map_location='cpu',weights_only=True)
        state=checkpoint_filter_fn(state,self.dino)
        self.dino.load_state_dict(state,strict=True)
        self.dino=self.dino.to(self.device).eval()
        self.mean=torch.tensor([.485,.456,.406],device=self.device)[None,:,None,None]
        self.std=torch.tensor([.229,.224,.225],device=self.device)[None,:,None,None]
        print('Pose providers:',self.providers,flush=True)

    @torch.inference_mode()
    def encode(self,image):
        return self.encode_batch([image])[0]

    @torch.inference_mode()
    def encode_batch(self,images):
        rgb=np.stack([cv2.cvtColor(cv2.resize(image,(224,224)),cv2.COLOR_BGR2RGB) for image in images])
        x=torch.from_numpy(rgb).to(self.device).permute(0,3,1,2).float()/255
        with torch.autocast(device_type=self.device,enabled=self.device=='cuda',dtype=torch.float16):
            tokens=self.dino.forward_features((x-self.mean)/self.std)[:,1:]
        assert tokens.shape[1:]==(256,384),tokens.shape
        # Retain an 8x8 spatial lattice; do not collapse the image to a pooled vector.
        grid=tokens.float().transpose(1,2).reshape(len(images),384,16,16)
        return F.avg_pool2d(grid,2).flatten(2).transpose(1,2).cpu().numpy().astype(np.float16)

def scene_roi(boxes,width,height):
    if not len(boxes): return (0,0,width,height)
    h=max(float(np.median(boxes.height)),8.)
    x1=max(0,int(boxes.left.min()-3*h));x2=min(width,int((boxes.left+boxes.width).max()+3*h))
    y1=max(0,int(boxes.top.min()-3*h));y2=min(height,int((boxes.top+boxes.height).max()+9*h))
    if x2-x1<64 or y2-y1<64: return (0,0,width,height)
    return x1,y1,x2,y2

def assign_pose(points,scores,boxes,id_to_slot,roi):
    result=np.zeros((N_PLAYERS,17,3),np.float32)
    assigned=np.zeros(N_PLAYERS,bool)
    if not len(boxes) or not len(points): return result,assigned,[]
    # RTMO coordinates are relative to the scene crop.
    points=points.copy();points[:,:,0]+=roi[0];points[:,:,1]+=roi[1]
    good=(scores[:,:5]>.2)
    denom=(scores[:,:5]*good).sum(1)
    heads=(points[:,:5]*(scores[:,:5]*good)[:,:,None]).sum(1)/np.maximum(denom[:,None],1e-6)
    scale=np.maximum(boxes.height.to_numpy(),8.)
    centers=np.column_stack([boxes.left+boxes.width/2,boxes.top+boxes.height/2])
    cost=np.linalg.norm(centers[:,None,:]-heads[None,:,:],axis=-1)/scale[:,None]
    valid_people=(denom>.2)&((scores>.2).sum(1)>=6)
    cost[:,~valid_people]=1e6
    rows,cols=linear_sum_assignment(cost)
    records=[]
    for row,col in zip(rows,cols):
        if cost[row,col]>2.5: continue
        box=boxes.iloc[row]
        slot=id_to_slot.get(int(box.nfl_player_id))
        if slot is None: continue
        normalized=(points[col]-centers[row])/scale[row]/6
        result[slot,:,:2]=np.clip(normalized,-4,4)
        result[slot,:,2]=np.clip(scores[col],0,1)
        assigned[slot]=True
        records.append((int(box.nfl_player_id),float(cost[row,col]),points[col],scores[col]))
    return result,assigned,records

def nearest_boxes(helmet_groups,frame):
    selected=[]
    for pid,g in helmet_groups.items():
        a=g.frame.to_numpy();j=int(np.searchsorted(a,frame))
        k=min((max(j-1,0),min(j,len(a)-1)),key=lambda i:(abs(a[i]-frame),a[i]))
        if abs(int(a[k])-frame)<=3:
            d=g.iloc[k].to_dict();d['offset']=int(a[k])-frame;selected.append(d)
    return pd.DataFrame(selected)

def extract_visual(split='train',plays=None,limit_steps=None,audit=False):
    folders();cv2.setNumThreads(2);torch.set_num_threads(4)
    metadata=pd.read_csv(DATA/f'{split}_video_metadata.csv')
    metadata['start_time']=pd.to_datetime(metadata.start_time,utc=True)
    tracking=pd.read_csv(DATA/f'{split}_player_tracking.csv',usecols=['game_play','step','datetime'])
    times=tracking.drop_duplicates(['game_play','step']).set_index(['game_play','step']).datetime
    helmets=pd.read_csv(DATA/f'{split}_baseline_helmets.csv')
    extractor=Extractor()
    target=CACHE/f'visual_{split}';target.mkdir(exist_ok=True)
    paths=sorted((CACHE/f'tracking_{split}').glob('*.npz'))
    if plays is not None: paths=[p for p in paths if p.stem in set(plays)]
    progress=[];start=time.monotonic()
    manifest_name='probe_manifest.csv' if limit_steps is not None else 'manifest.csv'
    for p in paths:
        play=p.stem;dest=target/play
        if limit_steps is not None: dest=target/(play+'_probe')
        if (dest/'complete.json').exists():
            progress.append(json.loads((dest/'complete.json').read_text(encoding='utf-8')));continue
        dest.mkdir(exist_ok=True)
        with np.load(p) as z:
            ids=z['ids'];lo=max(int(z['steps'][0]),int(z['target_steps'][0])-10)
            hi=min(int(z['steps'][-1]),int(z['target_steps'][-1])+10)
        steps=np.arange(lo,hi+1)
        if limit_steps is not None:
            center=(len(steps)-1)//2;steps=steps[max(0,center-limit_steps//2):max(0,center-limit_steps//2)+limit_steps]
        idmap={int(pid):i for i,pid in enumerate(ids) if pid>=0}
        shape=(len(steps),2)
        tokens=np.lib.format.open_memmap(dest/'tokens.npy',mode='w+',dtype='float16',shape=shape+(64,384))
        tokens[:]=0
        pose=np.zeros(shape+(N_PLAYERS,17,3),np.float16)
        pose_mask=np.zeros(shape+(N_PLAYERS,),bool)
        geometry=np.zeros(shape+(N_PLAYERS,6),np.float32)
        video_mask=np.zeros(shape,bool)
        decode_indices=np.full(shape,-1,np.int32)
        rois=np.zeros(shape+(4,),np.int32)
        audit_info=[]
        for v,view in enumerate(VIEWS):
            meta=metadata[(metadata.game_play==play)&(metadata.view==view)]
            if len(meta)!=1: continue
            video=f'{play}_{view}.mp4';cap=cv2.VideoCapture(str(DATA/split/video))
            if not cap.isOpened():cap.release();continue
            fps=cap.get(cv2.CAP_PROP_FPS);count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            hh=helmets[helmets.video.eq(video)]
            hg={int(pid):g.sort_values('frame') for pid,g in hh.groupby('nfl_player_id')}
            pending_images=[];pending_indices=[]
            for i,step in enumerate(steps):
                raw_time=times.get((play,int(step)))
                if raw_time is None: continue
                delta=(pd.Timestamp(raw_time)-meta.iloc[0].start_time).total_seconds()
                frame=int(np.floor(delta*fps+.5))
                decode_indices[i,v]=frame
                if not 0<=frame<count:continue
                # Forward grab avoids repeated key-frame seeks within a video.
                pos=int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                if frame<pos or frame-pos>30:cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
                else:
                    while int(cap.get(cv2.CAP_PROP_POS_FRAMES))<frame:
                        if not cap.grab():break
                ok,image=cap.read()
                if not ok:continue
                boxes=nearest_boxes(hg,frame+1)
                roi=scene_roi(boxes,image.shape[1],image.shape[0]);rois[i,v]=roi
                x1,y1,x2,y2=roi;crop=image[y1:y2,x1:x2]
                pending_images.append(crop.copy());pending_indices.append(i);video_mask[i,v]=True
                if len(pending_images)==8:
                    tokens[pending_indices,v]=extractor.encode_batch(pending_images)
                    pending_images=[];pending_indices=[]
                points,scores=extractor.pose(crop)
                pp,pm,records=assign_pose(points,scores,boxes,idmap,roi)
                pose[i,v]=pp;pose_mask[i,v]=pm
                for box in boxes.itertuples():
                    slot=idmap.get(int(box.nfl_player_id))
                    if slot is None:continue
                    geometry[i,v,slot]=[(box.left+box.width/2-x1)/(x2-x1),(box.top+box.height/2-y1)/(y2-y1),box.width/(x2-x1),box.height/(y2-y1),box.offset/3,1]
                if audit and i==len(steps)//2:
                    for pid,cost,pts,conf in records:
                        for k in range(17):
                            if conf[k]>.2:cv2.circle(image,tuple(np.rint(pts[k]).astype(int)),3,(30,220,50),-1)
                        cv2.putText(image,str(pid),tuple(np.rint(pts[0]).astype(int)),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,255),2)
                    cv2.imwrite(str(dest/f'pose_audit_{view}.jpg'),image)
                audit_info.append({'step':int(step),'view':view,'helmet_boxes':len(boxes),'pose_matches':int(pm.sum()),'detections':int(((scores>.2).sum(1)>=6).sum())})
            if pending_images:tokens[pending_indices,v]=extractor.encode_batch(pending_images)
            cap.release()
        tokens.flush();del tokens
        np.savez_compressed(dest/'observations.npz',steps=steps,pose=pose,pose_mask=pose_mask,geometry=geometry,video_mask=video_mask,decode_indices=decode_indices,rois=rois)
        pd.DataFrame(audit_info).to_csv(dest/'pose_coverage.csv',index=False)
        result={'game_play':play,'steps':len(steps),'video_frames':int(video_mask.sum()),'helmet_observations':int((geometry[...,5]>0).sum()),'pose_observations':int(pose_mask.sum()),'elapsed_total_seconds':round(time.monotonic()-start,2),'probe':limit_steps is not None}
        # Completion marker written last; interrupted caches are regenerated on resume.
        (dest/'complete.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        progress.append(result)
        print('VISUAL',split,len(progress),'/',len(paths),result,flush=True)
        pd.DataFrame(progress).to_csv(target/manifest_name,index=False)
    pd.DataFrame(progress).to_csv(target/manifest_name,index=False)
    return pd.DataFrame(progress)
