from pathlib import Path
import urllib.request,zipfile,json,hashlib

root=Path(r'E:\PycharmProjects\Player Contact Detection')
w=root/'weights';w.mkdir(exist_ok=True)
assets={
 'rtmo-s.zip':'https://download.openmmlab.com/mmpose/v1/projects/rtmo/onnx_sdk/rtmo-s_8xb32-600e_body7-640x640-dac2bf74_20231211.zip',
 'dinov2_vits14_pretrain.pth':'https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth'}
for name,url in assets.items():
    p=w/name
    if not p.exists():
        print('Downloading',name,flush=True)
        temp=p.with_suffix(p.suffix+'.part')
        urllib.request.urlretrieve(url,temp)
        temp.replace(p)
    if p.suffix=='.zip':
        with zipfile.ZipFile(p) as z:
            for member in z.infolist():
                target=(w/member.filename).resolve()
                assert target.is_relative_to(w.resolve())
            z.extractall(w)
    print(name,p.stat().st_size,flush=True)
(w/'assets.json').write_text(json.dumps({name:{'url':url,'sha256':hashlib.sha256((w/name).read_bytes()).hexdigest()} for name,url in assets.items()},indent=2),encoding='utf-8')
