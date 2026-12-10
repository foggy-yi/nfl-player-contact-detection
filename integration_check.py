from pathlib import Path
import sys,json,time
root=Path(r'E:\PycharmProjects\Player Contact Detection')
sys.path.insert(0,str(root/'src'))
import numpy as np,pandas as pd,torch
from torch.utils.data import DataLoader,Subset
from sklearn.metrics import matthews_corrcoef
from pcd.dataset import ContactDataset
from pcd.features import FEATURE_NAMES
from pcd.model import ContactUNO,contact_loss
from pcd.train import device_batch,seed_all,metrics,counts_at,mcc_counts

seed_all()
ds=ContactDataset(play_names=['58168_003392'])
record=ds.records['58168_003392']
idx=int(np.argmax(record['pp_y'].sum((1,2))+record['pg_y'].sum(1)))
batch=next(iter(DataLoader(Subset(ds,[idx,idx]),batch_size=2)))
assert all(torch.isfinite(v).all() for v in batch.values() if v.is_floating_point())
model=ContactUNO(len(FEATURE_NAMES),modality_dropout=0).cuda()
opt=torch.optim.AdamW(model.parameters(),lr=.001)
b=device_batch(batch);losses=[]
start=time.monotonic()
for step in range(30):
    model.train();opt.zero_grad()
    # Full precision isolates model/data correctness from AMP scaling.
    loss=contact_loss(model(b),b)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    torch.nn.utils.clip_grad_norm_(model.parameters(),1)
    opt.step();losses.append(float(loss.detach()))
assert losses[-1]<losses[0],losses
rng=np.random.default_rng(7)
y={kind:rng.integers(0,2,300) for kind in ['pp','pg']}
p={kind:rng.random(300) for kind in ['pp','pg']}
m=metrics(y,p)
manual=matthews_corrcoef(np.concatenate(list(y.values())),np.concatenate([p['pp']>=m['threshold_pp'],p['pg']>=m['threshold_pg']]))
assert abs(manual-m['mcc'])<1e-12
result={'play':'58168_003392','step':int(record['target_steps'][idx]),'real_batch_finite':True,'initial_loss':losses[0],
        'final_loss':losses[-1],'updates':len(losses),'elapsed_seconds':time.monotonic()-start,
        'mcc_matches_sklearn':True,'peak_allocated_MB':torch.cuda.max_memory_allocated()/1024**2}
(root/'outputs'/'integration_check.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2),flush=True)
