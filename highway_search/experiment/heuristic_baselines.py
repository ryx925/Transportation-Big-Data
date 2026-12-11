"""Geometry-only greedy coverage and prior-weighted receding horizon planning."""
import numpy as np
from scipy.ndimage import convolve
from scipy.sparse.csgraph import shortest_path
from prior_greedy import PriorGreedy, DELTAS


class CoverageGreedy(PriorGreedy):
    def __init__(self, road, allowed, prior=None):
        super().__init__(road,allowed,np.zeros_like(road),floor=1,miss_decay=0)

    def observe(self, position, local_detection):
        # Coverage ignores disease detections and the disease prior entirely.
        r,c=map(int,position)
        self.weights[max(0,r-2):r+3,max(0,c-2):c+3]=0


class RecedingHorizon(PriorGreedy):
    horizon=20
    execute_steps=5
    candidates_per_band=8

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        h,w=self.road.shape
        self.footprints=[]
        for r,c in self.cells:
            rr,cc=np.mgrid[max(0,r-2):min(h,r+3),max(0,c-2):min(w,c+3)]
            self.footprints.append((rr*w+cc).ravel())

    def act(self,position,battery,flying_cost):
        if self.route:return self.route.pop(0)
        start=int(self.index[tuple(position)])
        dist,pred=shortest_path(self.graph,directed=False,indices=start,
                                unweighted=True,return_predecessors=True)
        budget=int(np.ceil(max(0,battery)/flying_cost-1e-9))
        if budget<=0:return 4
        endpoint_gain=convolve(self.weights,self.kernel,mode='constant',cval=0)[self.allowed]
        ratio=endpoint_gain/(dist+1)
        # Fixed distance bands retain nearby and transit candidates, avoiding a
        # shortlist containing only adjacent views. Never tuned against test data.
        candidates=[]
        for low,high in ((0,5),(5,20),(20,np.inf)):
            ids=np.flatnonzero((dist>low)&(dist<=high)&(dist<=budget)&(endpoint_gain>1e-12))
            order=np.argsort(-ratio[ids],kind='stable')[:self.candidates_per_band]
            candidates.extend(ids[order].tolist())
        best_score=-1.;best_nodes=None
        for goal in candidates:
            nodes=[goal]
            while nodes[-1]!=start:nodes.append(int(pred[nodes[-1]]))
            nodes=nodes[::-1][:min(self.horizon,budget)+1]
            counts=np.bincount(np.concatenate([self.footprints[n] for n in nodes[1:]]),
                               minlength=self.weights.size)
            # Expected depletion under the same heuristic miss-decay model.
            # Each repeatedly observed cell contributes diminishing gain.
            score=float(np.dot(self.weights.ravel(),1-self.miss_decay**counts))
            if score>best_score+1e-12:
                best_score,best_nodes=score,nodes
        if best_nodes is None or best_score<1e-12:return 4
        self.route=[DELTAS.index(tuple(self.cells[b]-self.cells[a]))
                    for a,b in zip(best_nodes,best_nodes[1:])][:self.execute_steps]
        self.plans+=1
        return self.route.pop(0)
