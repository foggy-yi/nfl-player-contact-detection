from pathlib import Path
import subprocess,sys
root=Path(r'E:\PycharmProjects\Player Contact Detection')
dest=root/'submission_bundle'/'wheels';dest.mkdir(parents=True,exist_ok=True)
base=[sys.executable,'-m','pip','download','--dest',str(dest),'--no-deps','--index-url','https://pypi.org/simple','--timeout','60']
subprocess.run(base+['rtmlib==0.0.16','timm==1.0.28'],check=True)
subprocess.run(base+['flatbuffers','coloredlogs','humanfriendly'],check=True)
for version in ['311','312']:
    subprocess.run(base+['--platform','manylinux_2_27_x86_64','--python-version',version,'--implementation','cp','--only-binary=:all:','onnxruntime-gpu==1.20.2'],check=True)
