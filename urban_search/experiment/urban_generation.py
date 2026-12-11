"""10 m urban scenes with preserved density and metre-scale patch/noise sizes."""
import numpy as np
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
from drone_grid_env.envs.world.sim_world import SimWorld,SimWorldConfig,PriorKnowledge,Uncertainty

FAMILIES={'train':1,'validation':2,'test':3}
COVARIANCES=[4*np.array([[5.,8.],[8.,15.]]),4*np.array([[15.,0.],[0.,5.]])]


def generate_episode(fraction,seed):
    rng=np.random.default_rng(seed);cells=np.argwhere(fraction>0);eligible=len(cells)
    low,high=int(np.ceil(.1*eligible)),int(np.floor(.2*eligible))
    # Preserve the previous count distribution in units of eligible-road fraction.
    for _ in range(1000):
        n=int(np.round(rng.normal(100*eligible/683,30*eligible/683)))
        if low<=n<=high:break
    else:raise RuntimeError('Density sampler exhausted')
    k=max(1,int(np.round(rng.normal(3,2))))
    area=fraction[tuple(cells.T)].astype(float)
    centers=cells[rng.choice(eligible,k,replace=True,p=area/area.sum())]
    ids=rng.integers(0,2,k)
    terms=[multivariate_normal.logpdf(cells,mean=c,cov=COVARIANCES[j]) for c,j in zip(centers,ids)]
    logp=logsumexp(terms,axis=0)+np.log(area)
    p=np.maximum(np.exp(logp-logp.max()),1e-14);p/=p.sum()
    chosen=cells[rng.choice(eligible,n,replace=False,p=p)]
    objects=np.zeros(fraction.shape,bool);objects[tuple(chosen.T)]=True
    w=SimWorld.__new__(SimWorld);w.size=fraction.shape;w.rng=np.random.default_rng(int(seed)+2**40)
    w.config=SimWorldConfig(prior_knowledge=PriorKnowledge(None,(12,12),Uncertainty(1.,.00025,.20)))
    w._object_map=objects;w._prior_knowledge_map=None
    prior=w.prior_knowledge.copy()
    return objects,prior,prior[::8,::8].copy(),{'n_objects':n,'n_patches':k}
