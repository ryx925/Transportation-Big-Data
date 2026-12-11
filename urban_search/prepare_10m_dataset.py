"""Build urban 10 m geography, visibility and independent density-controlled scenes."""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import numpy as np
import shapely
from scipy.ndimage import label
import yaml

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'datasets/urban_density10_20_20261101'
DEST=ROOT/'datasets/urban_10m_fov5_density10_20'


def geography():
    metadata=json.loads((SOURCE/'geography/metadata.json').read_text())
    x0,y0,x1,y1=metadata['bounds_m']
    with sqlite3.connect(SOURCE/'geography/urban_environment.gpkg') as db:
        def shapes(table):
            out=[]
            for (blob,) in db.execute('SELECT geom FROM '+table):
                offset=8+(0,32,48,48,64)[(blob[3]>>1)&7]
                out.append(shapely.from_wkb(blob[offset:]))
            return shapely.union_all(out)
        buildings=shapes('building_footprints');roads=shapes('estimated_road_surface')
    rr,cc=np.indices((96,96))
    cells=shapely.box(x0+cc*10,y1-rr*10-10,x0+cc*10+10,y1-rr*10)
    bf=(shapely.area(shapely.intersection(cells,buildings))/100).astype(np.float32)
    rf=(shapely.area(shapely.intersection(cells,roads))/100).astype(np.float32)
    blocked=bf>=.5;components,n=label(~blocked)
    counts=np.bincount(components.ravel());counts[0]=0;free=components==counts.argmax()
    blocker=shapely.union_all(cells[blocked])
    visibility=np.zeros((96,96,5,5),bool)
    for r,c in np.argwhere(free):
        start=(x0+(int(c)+.5)*10,y1-(int(r)+.5)*10)
        endpoints=[];indices=[]
        for i in range(5):
            for j in range(5):
                nr,nc=int(r)+i-2,int(c)+j-2
                if not (0<=nr<96 and 0<=nc<96 and free[nr,nc]):continue
                if (nr,nc)==(r,c):visibility[r,c,i,j]=True;continue
                endpoints.append([start,(x0+(nc+.5)*10,y1-(nr+.5)*10)]);indices.append((i,j))
        if endpoints:
            clear=~shapely.intersects(shapely.linestrings(endpoints),blocker)
            for (i,j),v in zip(indices,clear):visibility[r,c,i,j]=v
    valid=np.argwhere(free)
    # Preserve old cell-center positions in metres, then snap to new free centers.
    anchors=[np.array(p)*2+.5 for p in metadata['starts_rc']]
    starts=[valid[np.argmin(((valid-p)**2).sum(axis=1))].tolist() for p in anchors]
    for name,array in {'road_fraction_raw':rf,'road_fraction':rf*free,'building_fraction':bf,
        'building_mask':blocked,'navigable_mask':free,'no_fly_mask':~free,'visibility_lookup':visibility}.items():
        np.save(DEST/f'data/{name}.npy',array)
    metadata.update(grid_shape=[96,96],cell_m=10,fov_cells=5,building_cells=int(blocked.sum()),
        navigable_cells=int(free.sum()),excluded_free_island_cells=int((~blocked&~free).sum()),
        raw_road_cells=int((rf>0).sum()),eligible_target_cells=int(((rf>0)&free).sum()),starts_rc=starts,
        buffer_rule='No highway road dilation; largest four-connected non-building region retained',
        building_threshold=.5,building_safety_buffer_m=0,
        obstruction_model='2D opaque raster footprint cells >=50%; no height or flight-altitude calibration')
    (DEST/'geography/metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    return metadata


def main():
    p=argparse.ArgumentParser();p.add_argument('--train',type=int,default=10000)
    p.add_argument('--validation',type=int,default=120);p.add_argument('--test',type=int,default=1000)
    args=p.parse_args()
    if min(args.train,args.validation,args.test)<=0:p.error('Positive split counts required')
    DEST.mkdir(parents=True,exist_ok=False)
    for name in ['data','configs','geography']:(DEST/name).mkdir()
    meta=geography();print(json.dumps(meta),flush=True)
    for mode in ['land','all_objects']:
        env=yaml.safe_load((SOURCE/f'configs/author_env_config_{mode}.yaml').read_text())
        env['drone'].update(battery_usage_flying=.1,fov={'height':5,'width':5})
        env['state_space']['global_map_reduce']=6
        env['world']['size']={'height':96,'width':96}
        env['world']['start_landing_zones']=[dict(h=1,w=1,x=r,y=c) for r,c in meta['starts_rc']]
        env['world']['n_objects']['dist_kwargs']={'loc':100*meta['eligible_target_cells']/683,'scale':30*meta['eligible_target_cells']/683}
        env['world']['objects_in_patch_position']['dist_kwargs']['cov']=[[[20,32],[32,60]],[[60,0],[0,20]]]
        env['world']['prior_knowledge']['uncertainty'].update(position=1.,false_positives=.00025)
        env['world']['observation_uncertainty'].update(position=.4,false_positives=.000025)
        (DEST/f'configs/author_env_config_{mode}.yaml').write_text(yaml.safe_dump(env,sort_keys=False))
        dqn=yaml.safe_load((SOURCE/f'configs/author_dqn_{mode}.yaml').read_text())
        dqn['DroneGridEnv-v0']['policy_kwargs']['features_extractor_kwargs']['config']['local_map']['conv_kernel_size']=3
        (DEST/f'configs/author_dqn_{mode}.yaml').write_text(yaml.safe_dump(dqn,sort_keys=False))
    sys.path.insert(0,str(SOURCE));import bootstrap
    sys.path.insert(0,str(ROOT/'experiment'))
    from urban_generation import generate_episode,FAMILIES
    fraction=np.load(DEST/'data/road_fraction.npy');eligible=int((fraction>0).sum())
    manifest={'grid_shape':[96,96],'cell_size_m':10,'area_side_m':960,'fov_cells':5,
        'eligible_target_cells':eligible,'target_fraction_bounds':[.1,.2],
        'object_count_bounds_inclusive':[int(np.ceil(.1*eligible)),int(np.floor(.2*eligible))],
        'count_rule':'round Normal(100*M/683,30*M/683), rejection within ceil(0.1*M)..floor(0.2*M)',
        'noise_rule':'position sigma doubled in cells; FP probability per cell divided by four; FN unchanged',
        'binary_target_semantics':'occupied 10 m road cell, not physical crack count; same density, not same disease locations',
        'split_type':'independent layouts on same geography; train/validation/test disjoint','splits':{}}
    seen=set()
    for split,family in FAMILIES.items():
        count=getattr(args,split);objects=np.empty((count,96,96),bool);priors=np.empty((count,96,96),np.uint8)
        small=np.empty((count,12,12),np.uint8);seeds=[];counts=[];patches=[];candidate=0
        for i in range(count):
            while True:
                seed=(family<<32)+candidate;candidate+=1
                o,pr,co,info=generate_episode(fraction,seed);digest=hashlib.sha256(o.tobytes()).digest()
                if digest not in seen:seen.add(digest);break
            objects[i]=o;priors[i]=pr;small[i]=co;seeds.append(seed);counts.append(info['n_objects']);patches.append(info['n_patches'])
        np.savez_compressed(DEST/f'data/{split}.npz',object_maps=objects,prior_maps=priors,prior_coarse=small,
            scenario_seed=np.array(seeds,np.uint64),n_objects=np.array(counts,np.uint16),n_patches=np.array(patches,np.uint16))
        manifest['splits'][split]={'episodes':count,'object_count_min':min(counts),'object_count_max':max(counts),'object_count_mean':float(np.mean(counts))}
        print(split,manifest['splits'][split],flush=True)
    manifest['all_object_layouts_unique']=True
    (DEST/'data/manifest.json').write_text(json.dumps(manifest,indent=2))
    (DEST/'SOURCE.json').write_text(json.dumps({'source':str(SOURCE),'prepare_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2))
    print('Urban 10 m dataset ready',flush=True)


if __name__=='__main__':main()
