"""Build an offline inference bundle without competition training data."""
from pathlib import Path
import shutil,json,subprocess,sys,hashlib,nbformat as n

root=Path(r'E:\PycharmProjects\Player Contact Detection')
training_notebook=root/'notebooks'/'07_train_validate.ipynb'
training_notes=n.read(training_notebook,as_version=4)
assert training_notes.cells[3].cell_type=='markdown'
training_notes.cells[3].source='''## 验证记录

每轮采用主间隔 0.02、含极端阈值的 PP/PG 联合搜索，以全量验证关系的合并 MCC 选择最佳轮次。08 Notebook 在最佳权重上采用 0.001 间隔细化最终阈值。

本 Notebook 的曲线与输出记录训练期间的轮次选择结果；最终阈值与提交指标记录于 08、10 Notebook 和 RESULTS.md。验证集用于模型选择，公开测试样例用于流程与格式检查。'''
n.write(training_notes,training_notebook)
bundle=root/'submission_bundle'
bundle.mkdir(exist_ok=True)
for folder in ['src','weights']:
    target=bundle/folder
    target.mkdir(exist_ok=True)
    if folder=='src':shutil.copytree(root/folder,target,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    else:
        for name in ['end2end.onnx','dinov2_vits14_pretrain.pth','assets.json']:
            shutil.copy2(root/'weights'/name,target/name)
for rel in ['outputs/cache/tracking_scaler.npz','outputs/cache/feature_schema.json','outputs/training/best.pt','outputs/training/thresholds.json']:
    dest=bundle/rel;dest.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(root/rel,dest)
manifest={'model':'identity-aligned UNO-inspired contact model','contains_training_data':False,
          'inference_inputs':['sample_submission.csv','test_player_tracking.csv','test_video_metadata.csv','test_baseline_helmets.csv','test/*.mp4']}
(bundle/'bundle_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')

notebook=n.v4.new_notebook(cells=[
    n.v4.new_markdown_cell('# Player Contact Detection — Offline Inference\n\n输入为官方测试数据和模型附件。附件包含源码、预训练权重、训练权重、标准化参数及离线安装包。推理不读取训练标签，不依赖公开测试回合编号。Kaggle 设置：GPU，Internet 关闭。'),
    n.v4.new_code_cell("""from pathlib import Path
import os,sys,shutil,subprocess
import importlib.util
INPUT=Path('/kaggle/input')
bundles=list(INPUT.rglob('bundle_manifest.json'))
assert len(bundles)==1, bundles
BUNDLE=bundles[0].parent
DATA=INPUT/'nfl-player-contact-detection'
assert (DATA/'sample_submission.csv').exists()
WORK=Path('/kaggle/working/pcd_runtime')
WORK.mkdir(exist_ok=True)
for name in ['src','weights','outputs']:
    shutil.copytree(BUNDLE/name,WORK/name,dirs_exist_ok=True)
os.environ['PCD_ROOT']=str(WORK)
os.environ['PCD_DATA']=str(DATA)
sys.path.insert(0,str(WORK/'src'))
for module,package in [('flatbuffers','flatbuffers'),('coloredlogs','coloredlogs'),('humanfriendly','humanfriendly')]:
    if importlib.util.find_spec(module) is None:
        subprocess.run([sys.executable,'-m','pip','install','--no-index','--find-links',str(BUNDLE/'wheels'),'--no-deps',package],check=True)
subprocess.run([sys.executable,'-m','pip','install','--no-index','--find-links',str(BUNDLE/'wheels'),
                '--no-deps','rtmlib==0.0.16','timm==1.0.28','onnxruntime-gpu==1.20.2'],check=True)
"""),
    n.v4.new_code_cell("""import torch
assert torch.cuda.is_available(), 'GPU accelerator required'
from pcd.features import build_tracking
from pcd.visual import extract_visual
from pcd.train import submit_predictions
build_tracking('test')
extract_visual('test')
submission=submit_predictions(dest=Path('/kaggle/working'))
assert Path('/kaggle/working/submission.csv').is_file()
print(submission.shape)
display(submission.head())
""")],metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
for cell in notebook.cells:
    if cell.cell_type=='code':compile(cell.source,'kaggle_inference','exec')
n.write(notebook,root/'notebooks'/'09_kaggle_inference.ipynb')
files=[]
for p in bundle.rglob('*'):
    if p.is_file():files.append({'path':str(p.relative_to(bundle)),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
(root/'outputs'/'bundle_files.json').write_text(json.dumps(files,indent=2),encoding='utf-8')
print('BUNDLE',bundle,'files',len(files),flush=True)
shutil.copy2(root/'outputs'/'submission'/'submission.csv',root/'submission.csv')
shutil.make_archive(str(root/'submission_bundle'),'zip',root_dir=bundle)
print('ZIP',root/'submission_bundle.zip',flush=True)
