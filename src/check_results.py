"""Validate finished artifacts and write the project execution record."""
from pathlib import Path
import json,sys,zipfile,importlib.metadata as metadata
import nbformat,pandas as pd,numpy as np,torch

root=Path(__file__).resolve().parent.parent
reports=[]
for p in sorted((root/'notebooks').glob('*.ipynb')):
    nb=nbformat.read(p,as_version=4);nbformat.validate(nb)
    code=[c for c in nb.cells if c.cell_type=='code']
    for cell in code:compile(cell.source,str(p),'exec')
    reports.append({'notebook':p.name,'code_cells':len(code),'executed':sum(c.execution_count is not None for c in code),
                    'error_outputs':sum(o.output_type=='error' for c in code for o in c.outputs)})
for report in reports:
    if report['notebook']!='09_kaggle_inference.ipynb':
        assert report['executed']==report['code_cells'] and report['error_outputs']==0,report
versions={}
for package in ['torch','torchvision','numpy','pandas','scipy','scikit-learn','opencv-python','rtmlib','onnxruntime-gpu','timm','nbformat','nbclient']:
    try:versions[package]=metadata.version(package)
    except metadata.PackageNotFoundError:versions[package]=None
checks={}
with zipfile.ZipFile(root/'submission_bundle.zip') as archive:
    assert archive.testzip() is None
checks['bundle_zip_integrity']='passed'
cache_quality=[]
for split in ['train','test']:
    manifest=pd.read_csv(root/'outputs'/'cache'/f'visual_{split}'/'manifest.csv')
    expected=len(list((root/'outputs'/'cache'/f'tracking_{split}').glob('*.npz')))
    assert len(manifest)==expected
    assert not manifest.game_play.duplicated().any()
    assert not manifest.probe.any()
    checks[f'{split}_visual_plays']=len(manifest)
    candidate_count=0
    for play in manifest.game_play:
        folder=root/'outputs'/'cache'/f'visual_{split}'/play
        tokens=np.load(folder/'tokens.npy',mmap_mode='r')
        with np.load(folder/'observations.npz') as z:
            assert tokens.shape==(len(z['steps']),2,64,384)
            assert np.diff(z['steps']).tolist()==[1]*(len(z['steps'])-1)
            assert np.isfinite(tokens).all() and np.isfinite(z['pose']).all() and np.isfinite(z['geometry']).all()
            assert ((z['pose'][...,2]>=0)&(z['pose'][...,2]<=1)).all()
            assert (tokens[~z['video_mask']]==0).all()
            assert (z['pose'][~z['pose_mask']]==0).all()
            assert not (z['pose_mask']&~z['video_mask'][:,:,None]).any()
            cache_quality.append({'split':split,'game_play':play,'video_frames':int(z['video_mask'].sum()),
                                  'helmet_observations':int((z['geometry'][...,5]>0).sum()),
                                  'pose_observations':int(z['pose_mask'].sum()),'finite':True})
        with np.load(root/'outputs'/'cache'/f'tracking_{split}'/f'{play}.npz') as z:
            assert np.isfinite(z['x']).all()
            assert not ((z['pp_y']>0)&~z['pp_mask']).any()
            assert not ((z['pg_y']>0)&~z['pg_mask']).any()
            candidate_count+=int(z['pp_mask'].sum()+z['pg_mask'].sum())
    checks[f'{split}_candidate_count']=candidate_count
pd.DataFrame(cache_quality).to_csv(root/'outputs'/'cache_quality.csv',index=False)
sample=pd.read_csv(root/'dataset'/'sample_submission.csv')
sub=pd.read_csv(root/'outputs'/'submission'/'submission.csv')
assert sub.columns.tolist()==['contact_id','contact']
assert sub.contact_id.equals(sample.contact_id)
assert sub.contact.isin([0,1]).all() and not sub.isna().any().any()
assert not sub.contact_id.duplicated().any()
checks['submission_rows']=len(sub)
assert checks['test_candidate_count']==len(sub)
assert checks['train_candidate_count']==4721618
checks['submission_positive_rows']=int(sub.contact.sum())
v=pd.read_csv(root/'outputs'/'training'/'validation_predictions.csv')
assert not v.contact_id.duplicated().any() and v.probability.between(0,1).all()
folds=pd.read_csv(root/'outputs'/'split_alignment'/'play_folds.csv')
label_times=pd.read_csv(root/'outputs'/'split_alignment'/'fold_label_statistics.csv')
assert len(v)==int(label_times[label_times.fold.eq(0)].rows.sum())
checks['validation_rows']=len(v)
record={'python':sys.executable,'gpu':torch.cuda.get_device_name(0),'versions':versions,'notebooks':reports,'checks':checks,
        'validation_metrics':json.loads((root/'outputs'/'training'/'thresholds.json').read_text()),
        'kaggle_submission_status':'not_uploaded_or_evaluated','public_test_is_independent_holdout':False}
record['best_epoch']=int(torch.load(root/'outputs'/'training'/'best.pt',map_location='cpu',weights_only=False)['epoch'])
(root/'outputs'/'execution_record.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
pd.DataFrame(reports).to_csv(root/'outputs'/'notebook_execution.csv',index=False)
history=pd.read_csv(root/'outputs'/'training'/'history.csv')
score=record['validation_metrics']
result_text=f'''# 实验记录

模型：轨迹、二维姿态与空间视觉特征融合的身份对齐 UNO 适配模型。

划分：比赛分组五折，固定第 0 折验证。首轮训练 192 个回合，验证 48 个回合。

训练：完成 {len(history)} 轮，最佳轮次为第 {record['best_epoch']} 轮。最终阈值细化后的验证合并 MCC 为 {score['mcc']:.6f}，PP MCC 为 {score['mcc_pp']:.6f}，PG MCC 为 {score['mcc_pg']:.6f}。

阈值：PP {score['threshold_pp']:.4f}，PG {score['threshold_pg']:.4f}。验证集用于轮次与阈值选择，以上数值为模型选择成绩。

公开测试提交文件：{len(sub)} 行，预测正例 {int(sub.contact.sum())} 行。列名、ID 顺序、唯一性、缺失值和二元值检查通过。

公开测试回合来自训练数据，未作为独立泛化评估。Kaggle 隐藏测试尚未提交或获得分数。

详细记录：outputs/execution_record.json、outputs/training/history.csv、outputs/training/validation_predictions.csv。
'''
(root/'RESULTS.md').write_text(result_text,encoding='utf-8')
print(json.dumps(record,ensure_ascii=False,indent=2))
