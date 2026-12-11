"""Generate road-constrained binary episodes; use the author's prior processing exactly."""
from pathlib import Path
import json, hashlib, argparse
import numpy as np
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
import bootstrap
from drone_grid_env.envs.world.sim_world import SimWorld, SimWorldConfig, PriorKnowledge, Uncertainty

ROOT=Path(__file__).resolve().parent
COVARIANCES=[np.array([[5.,8.],[8.,15.]]),np.array([[15.,0.],[0.,5.]])]
FAMILIES={'train':1,'validation':2,'test':3}

def generate_object_map(road_fraction,rng):
    """One target region per 20m cell; mix Gaussian patches then condition on road area.

    This road conditioning and on-road cluster centers are the task adaptation.
    Object count, patch count and covariance choices follow the paper's strong setup.
    """
    candidates=np.argwhere(road_fraction>0)
    n=min(len(candidates),max(1,int(np.round(rng.normal(100,30)))))
    k=max(1,int(np.round(rng.normal(3,2))))
    area_weights=road_fraction[tuple(candidates.T)].astype(np.float64)
    centers=candidates[rng.choice(len(candidates),size=k,replace=True,p=area_weights/area_weights.sum())]
    cov_ids=rng.integers(0,len(COVARIANCES),size=k)
    terms=np.array([multivariate_normal.logpdf(candidates,mean=center,cov=COVARIANCES[cov])
                    for center,cov in zip(centers,cov_ids)])
    logp=logsumexp(terms,axis=0)-np.log(k)+np.log(area_weights)
    # A floor prevents numerical underflow from leaving fewer than n eligible cells.
    probs=np.maximum(np.exp(logp-logp.max()),1e-14)
    probs/=probs.sum()
    selected=candidates[rng.choice(len(candidates),size=n,replace=False,p=probs)]
    result=np.zeros(road_fraction.shape,dtype=np.bool_)
    result[tuple(selected.T)]=True
    return result,{'n_objects':n,'n_patches':k,'centers_rc':centers.tolist(),'covariance_indices':cov_ids.tolist()}

def build_prior(objects,seed):
    """Exact author's uncertainty -> uint8 255 -> 4x4 block mean -> nearest repeat."""
    w=SimWorld.__new__(SimWorld)
    w.size=objects.shape
    w.rng=np.random.default_rng(seed)
    w.config=SimWorldConfig(prior_knowledge=PriorKnowledge(None,(12,12),Uncertainty(.5,.001,.20)))
    w._object_map=np.asarray(objects,dtype=np.bool_)
    w._prior_knowledge_map=None
    prior=w.prior_knowledge.copy()
    return prior,prior[::objects.shape[0]//12,::objects.shape[1]//12].copy()

def generate_episode(fraction,seed):
    objects,detail=generate_object_map(fraction,np.random.default_rng(seed))
    prior,coarse=build_prior(objects,int(seed)+2**40)
    return objects,prior,coarse,detail

def main(root=ROOT, cell_m=20):
    parser=argparse.ArgumentParser()
    parser.add_argument('--train',type=int,default=10000)
    parser.add_argument('--validation',type=int,default=120)
    parser.add_argument('--test',type=int,default=1000)
    args=parser.parse_args()
    fraction=np.load(root/'data/road_fraction.npy')
    manifest={'grid_shape':list(fraction.shape),'cell_size_m':cell_m,'area_side_m':960,
        'binary_target_semantics':'one affected road-intersecting region per occupied cell; not individual crack count',
        'split_type':'independent synthetic episode seeds on the SAME geography; no geographical holdout',
        'train_default':'online generation from train seed family; files are reproducible finite scenarios',
        'scenario_seed_families':'(family << 32) + index; families train=1, validation=2, test=3',
        'prior_seed_rule':'scenario_seed + 2**40','splits':{}}
    seen=set()
    for split in FAMILIES:
        count=getattr(args,split)
        objects=np.empty((count,*fraction.shape),dtype=np.bool_)
        priors=np.empty((count,*fraction.shape),dtype=np.uint8)
        coarse=np.empty((count,12,12),dtype=np.uint8)
        seeds=np.empty(count,dtype=np.uint64)
        n_objects=np.empty(count,dtype=np.uint16)
        n_patches=np.empty(count,dtype=np.uint16)
        info=[]
        candidate_index=0
        duplicates=0
        for i in range(count):
            while True:
                seed=(FAMILIES[split]<<32)+candidate_index
                candidate_index+=1
                objects[i],priors[i],coarse[i],detail=generate_episode(fraction,int(seed))
                digest=hashlib.sha256(objects[i].tobytes()).hexdigest()
                if digest not in seen: break
                duplicates+=1
            seeds[i]=seed
            seen.add(digest)
            n_objects[i]=detail['n_objects'];n_patches[i]=detail['n_patches']
            if i<3: info.append({'seed':int(seed),'object_map_sha256':digest,**detail})
        np.savez_compressed(root/f'data/{split}.npz',object_maps=objects,prior_maps=priors,
            prior_coarse=coarse,scenario_seed=seeds,n_objects=n_objects,n_patches=n_patches)
        manifest['splits'][split]={'episodes':count,'seed_min':int(seeds[0]),'seed_max':int(seeds[-1]),
            'object_count_min':int(n_objects.min()),'object_count_max':int(n_objects.max()),
            'object_count_mean':float(n_objects.mean()),'duplicate_layouts_resampled':duplicates,'examples':info}
        print(f'{split}: {count} episodes; binary objects mean={n_objects.mean():.2f}',flush=True)
    manifest['all_object_layouts_unique']=True
    (root/'data/manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    # Direct author's from_file format: row/column, space-delimited, unique coordinates.
    with np.load(root/'data/train.npz') as z:
        np.savetxt(root/'data/example_objects_rc.txt',np.argwhere(z['object_maps'][0]),fmt='%d')
    print('Data generation complete.',flush=True)

if __name__=='__main__': main()
