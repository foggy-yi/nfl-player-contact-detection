"""Trajectory features and dense identity-aligned targets. No model fitting."""
import json
import numpy as np
import pandas as pd
from .config import DATA, OUT, CACHE, N_PLAYERS, folders

POSITION_GROUPS = {
    'OL':('C','G','T','OT','OG','LS'), 'DL':('DE','DT','NT'),
    'LB':('LB','ILB','OLB','MLB'), 'DB':('CB','DB','S','FS','SS'),
    'QB':('QB',), 'RB':('RB','FB','HB'), 'WR':('WR',), 'TE':('TE',), 'ST':('K','P')}
BASE_NAMES = ['x_field','y_field','speed','acceleration','sa','step_distance',
              'direction_sin','direction_cos','orientation_sin','orientation_cos',
              'vx','vy','heading_alignment','home',
              'vx_observed_1','vy_observed_1','vx_observed_5','vy_observed_5',
              'speed_mean_5','speed_std_5','speed_change_5']
FEATURE_NAMES = BASE_NAMES + [f'position_{k}' for k in POSITION_GROUPS] + ['position_other']
RELATION_NAMES = ['distance','abs_dx','abs_dy','relative_speed','closing_speed',
                  'speed_sum','speed_absdiff','acceleration_sum','acceleration_absdiff',
                  'same_team','motion_alignment','orientation_alignment',
                  'past_distance_change_5','future_distance_change_5',
                  'past_distance_change_10','future_distance_change_10',
                  'past_valid_5','future_valid_5','past_valid_10','future_valid_10']

def load_candidates(split='train'):
    if split == 'train':
        d = pd.read_csv(DATA/'train_labels.csv',dtype={'nfl_player_id_1':str,'nfl_player_id_2':str})
    else:
        d = pd.read_csv(DATA/'sample_submission.csv')[['contact_id']]
        parts = d.contact_id.str.rsplit('_',n=3,expand=True)
        d['game_play'],d['step'] = parts[0],parts[1].astype(int)
        d['nfl_player_id_1'],d['nfl_player_id_2'] = parts[2],parts[3]
        d['contact'] = 0  # Placeholder is never used as a test loss target.
    assert not d.contact_id.duplicated().any()
    return d

def player_features(g):
    d = g.sort_values('step').copy()
    a = np.deg2rad(d.direction.to_numpy())
    b = np.deg2rad(d.orientation.to_numpy())
    values = [d.x_position/120, d.y_position/(160/3),d.speed,d.acceleration,d.sa,d.distance,
              np.sin(a),np.cos(a),np.sin(b),np.cos(b),d.speed*np.sin(a),d.speed*np.cos(a),np.cos(a-b),d.team.eq('home').astype(float)]
    for radius in (1,5):
        for col in ('x_position','y_position'):
            # Dense player steps are checked before this function is called.
            v = (d[col].shift(-radius)-d[col].shift(radius))/(.2*radius)
            # Edge rows use the nearest one-sided finite difference.
            edge = d[col].diff()/.1
            values.append(v.fillna(edge).fillna(d[col].diff(-1)/-.1).fillna(0))
    values += [d.speed.rolling(5,center=True,min_periods=1).mean(),
               d.speed.rolling(5,center=True,min_periods=1).std(ddof=0),
               (d.speed.shift(-5)-d.speed.shift(5)).fillna(0)]
    known = np.zeros(len(d),dtype=bool)
    for positions in POSITION_GROUPS.values():
        v = d.position.isin(positions).to_numpy()
        known |= v
        values.append(v)
    values.append(~known)
    return d, np.stack(values,axis=-1).astype(np.float32)

def build_tracking(split='train'):
    folders()
    dest = CACHE/f'tracking_{split}'
    dest.mkdir(exist_ok=True)
    t = pd.read_csv(DATA/f'{split}_player_tracking.csv')
    assert not t.duplicated(['game_play','step','nfl_player_id']).any()
    candidates = load_candidates(split)
    pg = candidates.nfl_player_id_2.eq('G')
    slot_rows, manifests = [],[]
    for play, group in t.groupby('game_play',sort=True):
        ids = np.sort(group.nfl_player_id.unique())
        assert len(ids)<=N_PLAYERS
        ids_pad = np.full(N_PLAYERS,-1,np.int64); ids_pad[:len(ids)]=ids
        lo,hi = int(group.step.min()),int(group.step.max())
        steps = np.arange(lo,hi+1)
        x = np.zeros((len(steps),N_PLAYERS,len(FEATURE_NAMES)),np.float32)
        mask = np.zeros((len(steps),N_PLAYERS),bool)
        xy = np.zeros((len(steps),N_PLAYERS,2),np.float32)
        for slot,pid in enumerate(ids):
            player = group[group.nfl_player_id.eq(pid)]
            d,f = player_features(player)
            assert d.step.diff().dropna().eq(1).all()
            index = d.step.to_numpy()-lo
            x[index,slot] = f
            mask[index,slot] = True
            xy[index,slot] = d[['x_position','y_position']].to_numpy()
            slot_rows.append({'game_play':play,'nfl_player_id':int(pid),'slot_idx':slot})
        sub = candidates[candidates.game_play.eq(play)]
        target_steps = np.sort(sub.step.unique())
        pp_y = np.zeros((len(target_steps),N_PLAYERS,N_PLAYERS),np.float32)
        pp_mask = np.zeros_like(pp_y,dtype=bool)
        pg_y = np.zeros((len(target_steps),N_PLAYERS),np.float32)
        pg_mask = np.zeros_like(pg_y,dtype=bool)
        idmap = {str(pid):i for i,pid in enumerate(ids)}
        smap = {s:i for i,s in enumerate(target_steps)}
        # Candidate rows retain their original identities for prediction export.
        ti = sub.step.map(smap).to_numpy()
        ii = sub.nfl_player_id_1.map(idmap)
        jj = sub.nfl_player_id_2.map(idmap)
        ground = sub.nfl_player_id_2.eq('G').to_numpy()
        assert ii.notna().all() and jj[~ground].notna().all()
        ii = ii.to_numpy(dtype=int)
        jj = jj.fillna(-1).to_numpy(dtype=int)
        ci = np.clip(sub.step.to_numpy()-lo,0,len(steps)-1)
        assert mask[ci,ii].all() and mask[ci[~ground],jj[~ground]].all()
        assert ((sub.step>=lo)&(sub.step<=hi)).all()
        y = sub.contact.to_numpy(np.float32)
        pg_y[ti[ground],ii[ground]]=y[ground]; pg_mask[ti[ground],ii[ground]]=True
        # Pair heads use slot order rather than the possibly unsorted submission ID order.
        a,b = np.minimum(ii[~ground],jj[~ground]),np.maximum(ii[~ground],jj[~ground])
        pp_y[ti[~ground],a,b]=y[~ground];pp_mask[ti[~ground],a,b]=True
        np.savez_compressed(dest/f'{play}.npz',steps=steps,ids=ids_pad,x=x,mask=mask,xy=xy,
                            target_steps=target_steps,pp_y=pp_y,pp_mask=pp_mask,pg_y=pg_y,pg_mask=pg_mask)
        manifests.append({'game_play':play,'tracking_steps':len(steps),'target_steps':len(target_steps),'players':len(ids),'candidates':len(sub)})
    slots = pd.DataFrame(slot_rows)
    if split=='train':
        previous = pd.read_csv(OUT/'split_alignment'/'player_slots.csv')
        check = slots.merge(previous,on=['game_play','nfl_player_id'],suffixes=('_new','_previous'),validate='one_to_one')
        assert len(check)==len(slots) and check.slot_idx_new.eq(check.slot_idx_previous).all()
    slots.to_csv(dest/'player_slots.csv',index=False)
    pd.DataFrame(manifests).to_csv(dest/'manifest.csv',index=False)
    print(split, pd.DataFrame(manifests).sum(numeric_only=True).to_dict(),flush=True)
    return pd.DataFrame(manifests)

def fit_scaler():
    folds = pd.read_csv(OUT/'split_alignment'/'play_folds.csv')
    total=np.zeros(len(FEATURE_NAMES),np.float64); square=total.copy(); count=0
    for play in folds.loc[folds.split.eq('train'),'game_play']:
        with np.load(CACHE/'tracking_train'/f'{play}.npz') as z:
            a=z['x'][z['mask']].astype(np.float64)
        total+=a.sum(0);square+=(a*a).sum(0);count+=len(a)
    mean=total/count;std=np.sqrt(np.maximum(square/count-mean**2,0))
    std=np.where(std<1e-4,1,std)
    np.savez(CACHE/'tracking_scaler.npz',mean=mean.astype('float32'),std=std.astype('float32'))
    schema={'features':FEATURE_NAMES,'relation_features':RELATION_NAMES,'fit_split':'train_only','fit_rows':count,
            'coordinate_unit':'yards','step_seconds':.1,'angle_unit_original':'degrees','window_offsets':list(range(-10,11)),
            'feature_notes':{'x_field':'x_position/120','y_field':'y_position/(160/3)','vx':'speed*sin(direction)',
                             'vy':'speed*cos(direction)','step_distance':'tracking distance; not inter-player distance',
                             'centered_differences':'offline full-play inference; no target labels used'}}
    (CACHE/'feature_schema.json').write_text(json.dumps(schema,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Scaler fit rows:',count,flush=True)
    return pd.DataFrame({'feature':FEATURE_NAMES,'mean':mean,'std':std})

def prepare_tracking():
    train=build_tracking('train');test=build_tracking('test');scaler=fit_scaler()
    return train,test,scaler
