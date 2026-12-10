from pathlib import Path
import sys,time,json
root=Path(r'E:\PycharmProjects\Player Contact Detection');sys.path.insert(0,str(root/'src'))
import torch
from torch.utils.data import DataLoader
from pcd.dataset import ContactDataset
from pcd.model import ContactUNO,contact_loss
from pcd.features import FEATURE_NAMES
from pcd.train import seed_all,device_batch
seed_all();torch.cuda.synchronize()
t=time.monotonic();ds=ContactDataset(play_names=['58168_003392'])
loader=DataLoader(ds,batch_size=16,pin_memory=True,num_workers=0)
batch=next(iter(loader));load_initial=time.monotonic()-t
t=time.monotonic();[next(iter(loader)) for _ in range(5)];load_seconds=(time.monotonic()-t)/5
model=ContactUNO(len(FEATURE_NAMES)).cuda();opt=torch.optim.AdamW(model.parameters(),lr=.0002)
scaler=torch.amp.GradScaler('cuda',init_scale=256.)
b=device_batch(batch)
def step():
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.float16):loss=contact_loss(model(b),b)
    scaler.scale(loss).backward();scaler.step(opt);scaler.update()
step();torch.cuda.synchronize()
t=time.monotonic()
for _ in range(5):step()
torch.cuda.synchronize();gpu_seconds=(time.monotonic()-t)/5
result={'initial_load_seconds':load_initial,'warm_batch_build_seconds':load_seconds,'gpu_step_seconds_contended':gpu_seconds}
(root/'outputs'/'training_profile.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(result,flush=True)
