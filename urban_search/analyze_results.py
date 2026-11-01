"""Audit the completed urban DQN experiment and decompose missed targets."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'runs/urban_land_density10_20_seed1234_20261101'
DATA=ROOT/'datasets/urban_density10_20_20261101'
OUT=ROOT/'results/analysis_20261101'
OUT.mkdir(parents=True,exist_ok=True)


def main():
    status=json.loads((RUN/'status.json').read_text())
    assert status['status']=='complete' and status['timesteps']==4362984
    rows=json.loads((RUN/'test_episodes.json').read_text())
    summary=json.loads((RUN/'test_summary.json').read_text())
    best=json.loads((RUN/'best_validation.json').read_text())
    validations=[json.loads(s) for s in (RUN/'validation.jsonl').read_text().splitlines() if s.strip()]
    assert len(rows)==1000 and [r['scenario_index'] for r in rows]==list(range(1000))
    assert best['mean_reward']==max(v['mean_reward'] for v in validations)
    assert any(v['timesteps']==best['timesteps'] for v in validations)
    for name in ('found_fraction','reward','path_m','steps','road_coverage','invalid_moves','battery_exhausted'):
        a=np.array([r[name] for r in rows],dtype=float)
        assert np.isclose(a.mean(),summary['mean_'+name])
        assert np.isclose(a.std(ddof=1),summary['std_'+name])
    original_hashes=json.loads((RUN/'source_manifest.json').read_text())
    for name,digest in original_hashes.items():
        assert hashlib.sha256((RUN/'source'/name).read_bytes()).hexdigest()==digest
    road=np.load(DATA/'data/road_fraction.npy')>0
    free=np.load(DATA/'data/navigable_mask.npy')
    lookup=np.load(DATA/'data/visibility_lookup.npy')
    with np.load(DATA/'data/test.npz') as z:
        target_maps=z['object_maps'];seeds=z['scenario_seed'];counts=z['n_objects']
    augmented=[]
    for row in rows:
        i=row['scenario_index'];path=np.array(row['path_rc'],dtype=int)
        assert row['scenario_seed']==int(seeds[i])
        assert row['n_objects']==int(counts[i])==int(target_maps[i].sum())
        assert 69<=row['n_objects']<=136
        assert free[path[:,0],path[:,1]].all()
        assert (np.abs(np.diff(path,axis=0)).sum(axis=1)==1).all()
        assert np.isclose(row['path_m'],20*(len(path)-1))
        land=row['steps']-(len(path)-1)-row['invalid_moves']
        assert land in (0,1)
        if not row['battery_exhausted']:assert land==1
        visible=np.zeros((58,58),bool)
        for r,c in path:visible[r:r+11,c:c+11]|=lookup[r,c]
        visible=visible[5:53,5:53]
        assert np.isclose(np.count_nonzero(visible&road)/road.sum(),row['road_coverage'])
        n_visible=int(np.count_nonzero(visible&target_maps[i]))
        assert row['found']<=n_visible
        assert np.isclose(row['found']/row['n_objects'],row['found_fraction'])
        n_never=row['n_objects']-n_visible
        n_visible_missed=n_visible-row['found']
        start='A' if row['path_rc'][0]==[2,3] else 'B'
        assert row['path_rc'][0] in ([2,3],[45,45])
        entry={k:v for k,v in row.items() if k not in ('path_rc','found_at_steps')}
        entry.update(start_zone=start,land_action_count=land,immediate_land=bool(row['steps']==1 and land==1),
            visible_targets=n_visible,visible_target_fraction=n_visible/row['n_objects'],
            never_visible_targets=n_never,never_visible_fraction=n_never/row['n_objects'],
            visible_but_not_found=n_visible_missed,visible_but_not_found_fraction=n_visible_missed/row['n_objects'],
            initial_found_fraction=row['initial_found']/row['n_objects'])
        augmented.append(entry)
    with (OUT/'test_metrics_audited.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(augmented[0]));w.writeheader();w.writerows(augmented)
    valkeys=['timesteps','mean_found_fraction','std_found_fraction','mean_reward','std_reward',
             'mean_path_m','mean_road_coverage','mean_invalid_moves','mean_battery_exhausted']
    with (OUT/'validation_curve.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=valkeys,extrasaction='ignore');w.writeheader();w.writerows(validations)
    a=np.array([r['found_fraction'] for r in rows])
    immediate=[r for r in augmented if r['immediate_land']]
    exhausted=[r for r in augmented if r['battery_exhausted']]
    decomposition={name:float(np.mean([r[name] for r in augmented])) for name in
        ('found_fraction','visible_target_fraction','never_visible_fraction','visible_but_not_found_fraction','initial_found_fraction')}
    assert np.isclose(decomposition['found_fraction']+decomposition['never_visible_fraction']+
                      decomposition['visible_but_not_found_fraction'],1.)
    starts={}
    for start in ('A','B'):
        group=[r for r in augmented if r['start_zone']==start]
        starts[start]={'episodes':len(group),'mean_found_fraction':float(np.mean([r['found_fraction'] for r in group])),
            'mean_path_m':float(np.mean([r['path_m'] for r in group])),
            'immediate_land_count':sum(r['immediate_land'] for r in group),
            'battery_exhausted_count':sum(r['battery_exhausted'] for r in group)}
    ranked=sorted(rows,key=lambda r:r['found_fraction'])
    selected=[
        ('immediate_land',next(r for r in rows if r['steps']==1 and r['found']==0)),
        ('median',ranked[len(ranked)//2]),
        ('best_found',ranked[-1]),
        ('battery_exhaustion',max((r for r in rows if r['battery_exhausted']),key=lambda r:r['invalid_moves']))]
    selection=[{'role':role,'scenario_index':row['scenario_index'],
                'selection_rule':{'immediate_land':'first test index with steps=1 and found=0',
                    'median':'upper middle in full-sample found-fraction rank',
                    'best_found':'last in full-sample found-fraction rank',
                    'battery_exhaustion':'maximum invalid moves among battery-exhausted cases'}[role]}
               for role,row in selected]
    (OUT/'case_selection.json').write_text(json.dumps(selection,indent=2),encoding='utf-8')
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    stats={'training':status,'selected_training_step':best['timesteps'],'best_validation':best,
        'test':summary,'median_found_fraction':float(np.median(a)),
        'q25_found_fraction':float(np.quantile(a,.25)),'q75_found_fraction':float(np.quantile(a,.75)),
        'zero_found_count':int((a==0).sum()),'full_found_count':int((a==1).sum()),
        'at_least_80_percent_count':int((a>=.8).sum()),'immediate_land_count':len(immediate),
        'immediate_land_zero_found_count':sum(r['found']==0 for r in immediate),
        'battery_exhausted_count':len(exhausted),
        'mean_found_excluding_immediate_land':float(np.mean([r['found_fraction'] for r in augmented if not r['immediate_land']])),
        'low_found_early_land_count':sum(r['land_action_count']==1 and r['steps']<=10 and r['found_fraction']<.2 for r in augmented),
        'median_invalid_moves':float(np.median([r['invalid_moves'] for r in rows])),
        'invalid_moves_exhausted_total':sum(r['invalid_moves'] for r in exhausted),
        'invalid_moves_all_total':sum(r['invalid_moves'] for r in augmented),
        'decomposition':decomposition,'start_zones':starts,'validation_checkpoints':len(validations),
        'first_validation':validations[0],'last_validation':validations[-1],
        'density_count_min':int(counts.min()),'density_count_max':int(counts.max()),
        'cases':selection,'selected_model_sha256':digest(RUN/'best_model.zip'),
        'test_data_sha256':digest(DATA/'data/test.npz'),
        'source_recomputed':{'metrics':True,'geometry_and_paths':True,'visible_target_accounting':True,
                             'validation_selection':True,'source_snapshot_hashes':True}}
    (OUT/'analysis_summary.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in stats.items() if k not in
        ('training','test','best_validation','first_validation','last_validation','cases')},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
