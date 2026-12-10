from pathlib import Path
import sys,asyncio
import nbformat
from nbclient import NotebookClient
if sys.platform=='win32':asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
root=Path(r'E:\PycharmProjects\Player Contact Detection')
for name in sys.argv[1:]:
    path=root/'notebooks'/name
    nb=nbformat.read(path,as_version=4)
    def progress(cell,cell_index,**kwargs): print(name,'CELL',cell_index,cell.source.splitlines()[0][:80],flush=True)
    def finished(cell,cell_index,**kwargs):
        for o in cell.get('outputs',[]):
            if o.output_type=='stream':print(o.text[-3000:],flush=True)
    client=NotebookClient(nb,timeout=None,kernel_name='player-contact-gpu',resources={'metadata':{'path':str(path.parent)}},on_cell_start=progress,on_cell_executed=finished)
    try:client.execute()
    finally:nbformat.write(nb,path)
    print('SAVED',name,flush=True)
