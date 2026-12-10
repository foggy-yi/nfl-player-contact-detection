import json,time,random,math
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from .config import OUT,CACHE,SEED
from .dataset import ContactDataset,PAIRS
from .features import FEATURE_NAMES,load_candidates
from .model import ContactUNO,contact_loss

def seed_all(seed=SEED):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=True

def device_batch(batch,device='cuda'):
    return {k:v.to(device,non_blocking=True) for k,v in batch.items()}

def counts_at(y,p,thresholds):
    order=np.argsort(p);a=np.asarray(y,dtype=np.int64)[order]
    prefix=np.concatenate([[0],a.cumsum()]);indices=np.searchsorted(np.asarray(p)[order],thresholds,side='left')
    tp=prefix[-1]-prefix[indices];fp=len(a)-indices-tp;fn=prefix[-1]-tp;tn=indices-prefix[indices]
    return np.stack([tp,fp,fn,tn],axis=-1).astype(np.float64)

def mcc_counts(c):
    tp,fp,fn,tn=np.moveaxis(c,-1,0)
    den=np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    return np.divide(tp*tn-fp*fn,den,out=np.zeros_like(den,dtype=float),where=den>0)

def metrics(y,p):
    thresholds=np.unique(np.concatenate([np.linspace(.02,.98,49),[.002,.005,.01,.99,.995,.998]]))
    pc=counts_at(y['pp'],p['pp'],thresholds);gc=counts_at(y['pg'],p['pg'],thresholds)
    scores=mcc_counts(pc[:,None]+gc[None,:])
    ii,jj=np.unravel_index(np.argmax(scores),scores.shape)
    return {'mcc':float(scores[ii,jj]),'threshold_pp':float(thresholds[ii]),'threshold_pg':float(thresholds[jj]),
            'mcc_pp':float(mcc_counts(pc[ii])),'mcc_pg':float(mcc_counts(gc[jj])),
            'mcc_fixed_05':float(mcc_counts(counts_at(y['pp'],p['pp'],[.5])[0]+counts_at(y['pg'],p['pg'],[.5])[0]))}

@torch.inference_mode()
def predict(model,dataset,batch_size=16,with_targets=True):
    model.eval();loader=DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=0,pin_memory=True)
    predictions=[];targets={'pp':[],'pg':[]};probs={'pp':[],'pg':[]}
    start=time.monotonic()
    for bi,batch in enumerate(loader):
        ids=batch['item_index'].numpy();batch=device_batch(batch)
        with torch.autocast('cuda',dtype=torch.float16):out=model(batch)
        pp,pg=(v.float().sigmoid().cpu().numpy() for v in out)
        predictions.extend((int(idx),a,b) for idx,a,b in zip(ids,pp,pg))
        if with_targets:
            for name,values in [('pp',pp),('pg',pg)]:
                mask=batch[name+'_mask'].cpu().numpy()
                targets[name].append(batch[name+'_y'].cpu().numpy()[mask]);probs[name].append(values[mask])
        if bi%100==0:print('PREDICT',bi,'/',len(loader),'seconds',round(time.monotonic()-start,1),flush=True)
    if with_targets:
        targets={k:np.concatenate(v) for k,v in targets.items()};probs={k:np.concatenate(v) for k,v in probs.items()}
    return predictions,targets,probs

def prediction_frame(dataset,predictions,with_targets=True):
    rows=[]
    for index,pp,pg in predictions:
        play,k=dataset.items[index];r=dataset.records[play];step=int(r['target_steps'][k]);ids=r['ids']
        for pair_index,(i,j) in enumerate(PAIRS):
            if not r['pp_mask'][k,i,j]:continue
            a,b=sorted([int(ids[i]),int(ids[j])])
            row={'contact_id':f'{play}_{step}_{a}_{b}','kind':'PP','probability':float(pp[pair_index])}
            if with_targets:row['target']=int(r['pp_y'][k,i,j])
            rows.append(row)
        for i in np.flatnonzero(r['pg_mask'][k]):
            row={'contact_id':f'{play}_{step}_{int(ids[i])}_G','kind':'PG','probability':float(pg[i])}
            if with_targets:row['target']=int(r['pg_y'][k,i])
            rows.append(row)
    return pd.DataFrame(rows)

def smoke_test():
    seed_all();device='cuda';B,T,N=2,21,22
    model=ContactUNO(len(FEATURE_NAMES)).to(device)
    b={'tracking':torch.randn(B,T,N,len(FEATURE_NAMES),device=device),
       'track_mask':torch.ones(B,T,N,device=device,dtype=torch.bool),
       'tokens':torch.randn(B,T,2,64,384,device=device),
       'video_mask':torch.ones(B,T,2,device=device,dtype=torch.bool),
       'geometry':torch.rand(B,T,2,N,6,device=device),'pose':torch.rand(B,T,2,N,17,3,device=device),
       'pose_mask':torch.ones(B,T,2,N,device=device,dtype=torch.bool),
       'relative':torch.randn(B,len(PAIRS),20,device=device),
       'pp_y':torch.randint(0,2,(B,len(PAIRS)),device=device).float(),'pg_y':torch.randint(0,2,(B,N),device=device).float(),
       'pp_mask':torch.ones(B,len(PAIRS),device=device,dtype=torch.bool),'pg_mask':torch.ones(B,N,device=device,dtype=torch.bool)}
    scaler=torch.amp.GradScaler('cuda',init_scale=256.)
    model.train();optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3)
    with torch.autocast('cuda',dtype=torch.float16):outputs=model(b);loss=contact_loss(outputs,b)
    assert all(torch.isfinite(v).all() for v in outputs) and torch.isfinite(loss)
    scaler.scale(loss).backward();scaler.unscale_(optimizer)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    scaler.step(optimizer);scaler.update()
    model.eval()
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
        before=model(b)
        # Object identity reordering must only reorder pair and ground outputs.
        perm=torch.arange(N,device=device);perm[0],perm[1]=1,0
        changed=dict(b)
        for name in ['tracking','track_mask']:changed[name]=b[name][:,:,perm]
        for name in ['pose','pose_mask','geometry']:changed[name]=b[name][:,:,:,perm]
        inverse={tuple(pair):idx for idx,pair in enumerate(PAIRS.tolist())}
        pair_map=[inverse[tuple(sorted([int(perm[i]),int(perm[j])]))] for i,j in PAIRS]
        changed['relative']=b['relative'][:,pair_map]
        after=model(changed)
        err=max((after[0]-before[0][:,pair_map]).abs().max().item(),(after[1]-before[1][:,perm]).abs().max().item())
        assert err<.03,err
        b['video_mask'][:]=False;b['pose_mask'][:]=False;b['geometry'][:]=0
        b['track_mask'][:,:,21]=False
        missing=model(b)
        assert all(torch.isfinite(v).all() for v in missing)
    result={'gpu':torch.cuda.get_device_name(0),'loss':float(loss.detach()),'permutation_max_error':err,
            'missing_visual_finite':True,'peak_allocated_MB':torch.cuda.max_memory_allocated()/1024**2,
            'parameters':sum(p.numel() for p in model.parameters())}
    print(json.dumps(result,indent=2),flush=True)
    OUT.mkdir(exist_ok=True);(OUT/'model_smoke_test.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result

def train_model(epochs=16,batch_size=16,patience=5):
    seed_all();dest=OUT/'training';dest.mkdir(exist_ok=True)
    train=ContactDataset(subset='train');validation=ContactDataset(subset='validation')
    model_args={'track_dim':len(FEATURE_NAMES),'dim':128,'relations':32,'background':4,'modality_dropout':.15}
    model=ContactUNO(**model_args).cuda();opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=.01)
    loader=DataLoader(train,batch_size=batch_size,shuffle=True,num_workers=0,pin_memory=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=256.)
    history=[];best=-1;stale=0;start_epoch=1
    if (dest/'last.pt').exists():
        state=torch.load(dest/'last.pt',map_location='cpu',weights_only=False)
        model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);scaler.load_state_dict(state['scaler'])
        history=state['history'];best=state['best'];stale=state['stale'];start_epoch=state['epoch']+1
        print('RESUME epoch',start_epoch,flush=True)
        if stale>=patience:
            print('Checkpoint already reached early stopping; retain best model.',flush=True)
            return pd.DataFrame(history)
    for epoch in range(start_epoch,epochs+1):
        model.train();start=time.monotonic();total=0;seen=0
        lr=2e-4*(.15+.85*(1+math.cos(math.pi*(epoch-1)/epochs))/2)
        for g in opt.param_groups:g['lr']=lr
        for bi,batch in enumerate(loader):
            batch=device_batch(batch);opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):loss=contact_loss(model(batch),batch)
            if not torch.isfinite(loss):raise FloatingPointError(f'epoch={epoch},batch={bi}')
            scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            scaler.step(opt);scaler.update();total+=float(loss.detach())*len(batch['tracking']);seen+=len(batch['tracking'])
            if bi%100==0:
                status={'stage':'training','epoch':epoch,'batch':bi,'batches':len(loader),'mean_loss':total/seen,'elapsed_seconds':time.monotonic()-start}
                (dest/'status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
                print('TRAIN',epoch,bi,'/',len(loader),'loss',round(total/seen,5),'seconds',round(time.monotonic()-start,1),flush=True)
        pred,y,p=predict(model,validation,batch_size)
        score=metrics(y,p);row={'epoch':epoch,'loss':total/seen,'lr':lr,'seconds':time.monotonic()-start,**score}
        history.append(row);print('EPOCH',json.dumps(row),flush=True)
        if score['mcc']>best:
            best=score['mcc'];stale=0
            checkpoint={'model':model.state_dict(),'model_args':model_args,'epoch':epoch,'metrics':score,'feature_names':FEATURE_NAMES}
            torch.save(checkpoint,dest/'best.pt')
            prediction_frame(validation,pred).to_csv(dest/'validation_predictions.csv',index=False)
            (dest/'thresholds.json').write_text(json.dumps(score,indent=2),encoding='utf-8')
        else:stale+=1
        pd.DataFrame(history).to_csv(dest/'history.csv',index=False)
        torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),
                    'epoch':epoch,'history':history,'best':best,'stale':stale},dest/'last.pt')
        if stale>=patience:print('EARLY STOP',epoch,flush=True);break
    print('BEST MCC',best,flush=True)
    return pd.DataFrame(history)

def submit_predictions(checkpoint=None,dest=None):
    checkpoint=Path(checkpoint or OUT/'training'/'best.pt')
    dest=Path(dest or OUT/'submission');dest.mkdir(exist_ok=True,parents=True)
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert state['feature_names']==FEATURE_NAMES, 'Feature order does not match the trained checkpoint'
    model=ContactUNO(**state['model_args']).cuda();model.load_state_dict(state['model'])
    dataset=ContactDataset(split='test',subset='all')
    pred,_,_=predict(model,dataset,with_targets=False)
    frame=prediction_frame(dataset,pred,with_targets=False)
    assert not frame.contact_id.duplicated().any()
    sample=load_candidates('test')[['contact_id']]
    # Reconstruct canonical keys, preserving sample row order and original ID spelling.
    parts=sample.contact_id.str.rsplit('_',n=3,expand=True)
    a=parts[2].astype(int);ground=parts[3].eq('G');b=pd.to_numeric(parts[3],errors='coerce').fillna(-1).astype(int)
    canonical=sample.copy()
    canonical['canonical_id']=[f'{play}_{step}_{aa}_G' if gg else f'{play}_{step}_{min(aa,bb)}_{max(aa,bb)}' for play,step,aa,bb,gg in zip(parts[0],parts[1],a,b,ground)]
    frame=frame.rename(columns={'contact_id':'canonical_id'})
    result=canonical.merge(frame,on='canonical_id',how='left',validate='one_to_one',sort=False)
    assert len(result)==len(sample) and result.probability.notna().all()
    assert np.isfinite(result.probability).all() and result.probability.between(0,1).all()
    threshold=np.where(result.kind.eq('PP'),state['metrics']['threshold_pp'],state['metrics']['threshold_pg'])
    result['contact']=(result.probability.to_numpy()>=threshold).astype('int8')
    result[['contact_id','probability','kind']].to_csv(dest/'test_probabilities.csv',index=False)
    submission=result[['contact_id','contact']]
    assert submission.contact_id.equals(sample.contact_id)
    submission.to_csv(dest/'submission.csv',index=False)
    print('SUBMISSION',dest/'submission.csv',len(submission),submission.contact.value_counts().to_dict(),flush=True)
    return submission
