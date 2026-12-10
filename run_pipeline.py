from pathlib import Path
import os,sys,json,runpy,traceback,time
os.environ['PYTHONIOENCODING']='utf-8'
root=Path(r'E:\PycharmProjects\Player Contact Detection')
local=Path(__file__).resolve().parent
status=root/'outputs'/'pipeline_state.json'
status.write_text(json.dumps({'state':'running','pid':os.getpid(),'started_unix':time.time()}),encoding='utf-8')
try:
    sys.argv=['run_project_notebook.py','05_visual_cache.ipynb','06_dataset_model_check.ipynb','07_train_validate.ipynb','08_predict_submission.ipynb','10_results.ipynb']
    runpy.run_path(str(local/'run_project_notebook.py'),run_name='__main__')
    runpy.run_path(str(local/'package_submission.py'),run_name='__main__')
    runpy.run_path(str(root/'src'/'check_results.py'),run_name='__main__')
except BaseException as error:
    status.write_text(json.dumps({'state':'failed','pid':os.getpid(),'error':repr(error),'ended_unix':time.time()}),encoding='utf-8')
    traceback.print_exc();raise
else:
    status.write_text(json.dumps({'state':'completed','pid':os.getpid(),'ended_unix':time.time()}),encoding='utf-8')
    print('ALL LOCAL STAGES COMPLETED',flush=True)
