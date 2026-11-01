"""Build an independent urban dataset by filtering original scene seeds.

The source generator is unmodified. Accept only seeds whose target count is
ceil(.10*eligible road cells) through floor(.20*eligible road cells), inclusive.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import shutil
import sys

import numpy as np

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'input/OSM_Urban_Buildings_Paper_Training_48x48_20m'
DEST=ROOT/'datasets/urban_density10_20_20261101'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--train',type=int,default=10000)
    parser.add_argument('--validation',type=int,default=120)
    parser.add_argument('--test',type=int,default=1000)
    args=parser.parse_args()
    if min(args.train,args.validation,args.test)<=0:
        parser.error('All split sizes must be positive')
    DEST.mkdir(parents=True,exist_ok=False)
    for name in ('vendor','configs','geography','tests'):
        shutil.copytree(SOURCE/name,DEST/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for name in ('bootstrap.py','preprocess.py','highway_env.py'):
        shutil.copy2(SOURCE/name,DEST/name)
    (DEST/'data').mkdir()
    for src in (SOURCE/'data').glob('*.npy'):
        shutil.copy2(src,DEST/'data'/src.name)
    sys.path.insert(0,str(DEST))
    from preprocess import generate_episode,FAMILIES
    fraction=np.load(DEST/'data/road_fraction.npy')
    eligible=int(np.count_nonzero(fraction))
    low,high=math.ceil(.10*eligible),math.floor(.20*eligible)
    manifest={'grid_shape':[48,48],'cell_size_m':20,'area_side_m':960,
        'eligible_target_cells':eligible,'target_fraction_bounds':[.10,.20],
        'object_count_bounds_inclusive':[low,high],
        'count_rule':'Original round(Normal(100,30)) scene seeds accepted only if count is inside the inclusive bounds; no clipping or changes to the base generator.',
        'split_type':'Independent synthetic layouts on the same urban geography',
        'train_default':'Online sampling with the same count rejection and held-out layout exclusion',
        'scenario_seed_rule':'(family << 32)+candidate_index; train=1, validation=2, test=3',
        'prior_seed_rule':'scenario_seed+2**40','splits':{}}
    seen=set()
    for split,family in FAMILIES.items():
        count=getattr(args,split)
        maps=np.empty((count,48,48),bool)
        priors=np.empty((count,48,48),np.uint8)
        coarse=np.empty((count,12,12),np.uint8)
        seeds=np.empty(count,np.uint64)
        counts=np.empty(count,np.uint16)
        patches=np.empty(count,np.uint16)
        candidate=outside=duplicates=0
        examples=[]
        for i in range(count):
            while True:
                seed=(family<<32)+candidate
                candidate+=1
                # Avoid building a rejected scene/prior; this is exactly the
                # first RNG draw in the unmodified original generator.
                n=min(eligible,max(1,int(np.round(np.random.default_rng(seed).normal(100,30)))))
                if not low<=n<=high:
                    outside+=1
                    continue
                objects,prior,small,detail=generate_episode(fraction,seed)
                assert int(objects.sum())==n
                digest=hashlib.sha256(objects.tobytes()).digest()
                if digest in seen:
                    duplicates+=1
                    continue
                seen.add(digest)
                break
            maps[i]=objects;priors[i]=prior;coarse[i]=small;seeds[i]=seed
            counts[i]=n;patches[i]=detail['n_patches']
            if i<3:
                examples.append({'seed':seed,'layout_sha256':digest.hex(),**detail})
        np.savez_compressed(DEST/f'data/{split}.npz',object_maps=maps,prior_maps=priors,
            prior_coarse=coarse,scenario_seed=seeds,n_objects=counts,n_patches=patches)
        manifest['splits'][split]={'episodes':count,'object_count_min':int(counts.min()),
            'object_count_max':int(counts.max()),'object_count_mean':float(counts.mean()),
            'actual_fraction_min':float(counts.min()/eligible),
            'actual_fraction_max':float(counts.max()/eligible),
            'seed_min':int(seeds[0]),'seed_max':int(seeds[-1]),
            'candidates_outside_density':outside,'duplicate_layouts_resampled':duplicates,
            'examples':examples}
        print(json.dumps({'split':split,**{k:v for k,v in manifest['splits'][split].items()
                                          if k!='examples'}}),flush=True)
    manifest['all_object_layouts_unique']=True
    (DEST/'data/manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    provenance={'source_package':SOURCE.name,'working_dataset':DEST.name,
        'base_generator_modified':False,'urban_environment_modified':False,
        'prepared_by_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'original_archive_sha256':'84e368192f404ee44aed8ed9ebacfef25ec38f3416fc81b07fc02e52a0e04cb2'}
    (DEST/'SOURCE.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    checks={str(p.relative_to(DEST)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(DEST.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc'}
    (DEST/'checksums_sha256.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    print('Density-controlled urban dataset complete',flush=True)


if __name__=='__main__':
    main()
