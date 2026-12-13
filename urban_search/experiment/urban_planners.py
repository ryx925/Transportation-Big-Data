"""Public-map urban planners; footprints include line-of-sight occlusion."""
from pathlib import Path
import sys
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
sys.path.append(str(Path(__file__).resolve().parents[2]/'highway_search/experiment'))
from prior_greedy import PriorGreedy,DELTAS
from row_coverage import RowCoveragePlanner,path_actions


class VisibleGreedy(PriorGreedy):
    def __init__(self,road,allowed,prior,visibility,coverage=False):
        super().__init__(road,allowed,prior)
        self.coverage=coverage;self.visibility=visibility;self.radius=visibility.shape[-1]//2
        if coverage:self.weights=self.road.astype(float)
        h,w=road.shape;self.footprints=[];src=[];dst=[]
        for n,(r,c) in enumerate(self.cells):
            coords=np.argwhere(visibility[r,c])-self.radius+np.array([r,c])
            ids=coords[:,0]*w+coords[:,1];self.footprints.append(ids)
            src.extend([n]*len(ids));dst.extend(ids)
        self.views=csr_matrix((np.ones(len(dst)),(src,dst)),shape=(len(self.cells),h*w))

    def observe(self,position,local_detection):
        r,c=map(int,position);flat=self.weights.ravel()
        flat[self.footprints[self.index[r,c]]]*=0 if self.coverage else self.miss_decay
        if not self.coverage:
            for i,j in np.argwhere(local_detection&self.visibility[r,c]):
                flat[(r+int(i)-self.radius)*self.road.shape[1]+c+int(j)-self.radius]=0

    def act(self,position,battery,flying_cost):
        if self.route:return self.route.pop(0)
        start=int(self.index[tuple(position)])
        dist,pred=shortest_path(self.graph,directed=False,indices=start,unweighted=True,return_predecessors=True)
        gain=self.views@self.weights.ravel();scores=gain/(dist+1)
        scores[(dist==0)|(dist>np.ceil(max(0,battery)/flying_cost-1e-9))]=-np.inf
        goal=int(np.argmax(scores))
        if not np.isfinite(scores[goal]) or gain[goal]<1e-12:return 4
        nodes=[goal]
        while nodes[-1]!=start:nodes.append(int(pred[nodes[-1]]))
        nodes.reverse();self.route=[DELTAS.index(tuple(self.cells[b]-self.cells[a])) for a,b in zip(nodes,nodes[1:])]
        self.plans+=1
        return self.route.pop(0)


class VisibleRolling(VisibleGreedy):
    def act(self,position,battery,flying_cost):
        if self.route:return self.route.pop(0)
        start=int(self.index[tuple(position)]);budget=int(np.ceil(max(0,battery)/flying_cost-1e-9))
        if budget<=0:return 4
        dist,pred=shortest_path(self.graph,directed=False,indices=start,unweighted=True,return_predecessors=True)
        gain=self.views@self.weights.ravel();ratio=gain/(dist+1);candidates=[]
        for lo,hi in ((0,5),(5,20),(20,np.inf)):
            ids=np.flatnonzero((dist>lo)&(dist<=hi)&(dist<=budget)&(gain>1e-12))
            candidates.extend(ids[np.argsort(-ratio[ids],kind='stable')[:8]])
        best=-1.;selected=None
        for goal in candidates:
            nodes=[int(goal)]
            while nodes[-1]!=start:nodes.append(int(pred[nodes[-1]]))
            nodes=nodes[::-1][:min(20,budget)+1]
            counts=np.bincount(np.concatenate([self.footprints[n] for n in nodes[1:]]),minlength=self.weights.size)
            score=float(self.weights.ravel()@(1-self.miss_decay**counts))
            if score>best+1e-12:best,selected=score,nodes
        if selected is None or best<1e-12:return 4
        self.route=[DELTAS.index(tuple(self.cells[b]-self.cells[a])) for a,b in zip(selected,selected[1:])][:5]
        self.plans+=1
        return self.route.pop(0)


class VisibleRowPlanner(RowCoveragePlanner):
    def __init__(self,allowed,road,visibility):
        super().__init__(allowed,road,fov=int(visibility.shape[-1]))
        self.helper=VisibleGreedy(road,allowed,np.zeros_like(road),visibility,coverage=True)

    def mark(self,covered,cell):
        covered.ravel()[self.helper.footprints[self.helper.index[tuple(cell)]]]=True

    def connect(self,start,goal):
        h=self.helper;a=int(h.index[start]);b=int(h.index[goal])
        _,pred=shortest_path(h.graph,directed=False,indices=a,unweighted=True,return_predecessors=True)
        nodes=[b]
        while nodes[-1]!=a:
            n=int(pred[nodes[-1]])
            if n<0:raise ValueError('Unreachable waypoint')
            nodes.append(n)
        return [tuple(map(int,h.cells[n])) for n in nodes[::-1]]
