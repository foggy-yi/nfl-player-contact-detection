"""Final validation-only threshold refinement for the selected checkpoint."""
import json
import numpy as np
import pandas as pd
import torch
from .config import OUT
from .train import counts_at,mcc_counts

def refine_thresholds():
    folder=OUT/'training'
    path=folder/'best.pt'
    state=torch.load(path,map_location='cpu',weights_only=False)
    previous=state['metrics'].copy()
    predictions=pd.read_csv(folder/'validation_predictions.csv')
    assert not predictions.contact_id.duplicated().any()
    grid=np.unique(np.concatenate([np.linspace(.001,.999,999),[0.,1.,previous['threshold_pp'],previous['threshold_pg']]]))
    counts={}
    for kind in ['PP','PG']:
        d=predictions[predictions.kind.eq(kind)]
        counts[kind]=counts_at(d.target.to_numpy(),d.probability.to_numpy(),grid)
    scores=mcc_counts(counts['PP'][:,None]+counts['PG'][None,:])
    i,j=np.unravel_index(np.argmax(scores),scores.shape)
    refined={**previous,'mcc':float(scores[i,j]),'threshold_pp':float(grid[i]),'threshold_pg':float(grid[j]),
             'mcc_pp':float(mcc_counts(counts['PP'][i])),'mcc_pg':float(mcc_counts(counts['PG'][j])),
             'threshold_grid_spacing':.001}
    assert refined['mcc']>=previous['mcc']-1e-10
    backup=folder/'coarse_thresholds.json'
    if not backup.exists():backup.write_text(json.dumps(previous,indent=2),encoding='utf-8')
    state.setdefault('coarse_metrics',previous)
    state['metrics']=refined
    temporary=folder/'best_refined.tmp.pt'
    torch.save(state,temporary)
    temporary.replace(path)
    (folder/'thresholds.json').write_text(json.dumps(refined,indent=2),encoding='utf-8')
    report={'best_epoch':int(state['epoch']),'selection':'validation_only','grid_spacing':.001,
            'mcc_before':previous['mcc'],'mcc_after':refined['mcc'],
            'threshold_pp':refined['threshold_pp'],'threshold_pg':refined['threshold_pg']}
    (folder/'calibration.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)
    return refined
