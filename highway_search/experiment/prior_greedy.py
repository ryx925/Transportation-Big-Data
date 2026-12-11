"""Prior-weighted next-view greedy search with public geometry and observations."""
import numpy as np
from scipy.ndimage import convolve
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

DELTAS=((0,-1),(0,1),(-1,0),(1,0))


class PriorGreedy:
    def __init__(self, road, allowed, prior, floor=.01, miss_decay=.2):
        self.road=np.asarray(road,bool)
        self.allowed=np.asarray(allowed,bool)
        self.cells=np.argwhere(allowed)
        self.index=np.full(allowed.shape,-1,int)
        self.index[allowed]=np.arange(len(self.cells))
        src=[];dst=[]
        for i,(r,c) in enumerate(self.cells):
            for dr,dc in DELTAS:
                nr,nc=int(r)+dr,int(c)+dc
                if 0<=nr<allowed.shape[0] and 0<=nc<allowed.shape[1] and allowed[nr,nc]:
                    src.append(i);dst.append(self.index[nr,nc])
        self.graph=csr_matrix((np.ones(len(src)),(src,dst)),shape=(len(self.cells),len(self.cells)))
        # Prior intensities are heuristic weights, not calibrated probabilities.
        self.weights=(floor+np.asarray(prior,float)/255)*self.road
        self.miss_decay=miss_decay
        self.kernel=np.ones((5,5))
        self.route=[]
        self.plans=0

    def observe(self, position, local_detection):
        r,c=map(int,position)
        h,w=self.road.shape
        self.weights[max(0,r-2):min(h,r+3),max(0,c-2):min(w,c+3)]*=self.miss_decay
        # Mirror the detector's public local-to-map coordinate clipping.
        for dr,dc in np.argwhere(local_detection):
            nr,nc=np.clip([r+int(dr)-2,c+int(dc)-2],[0,0],[h-1,w-1])
            self.weights[nr,nc]=0

    def act(self, position, battery, flying_cost):
        if not self.route:
            start=int(self.index[tuple(position)])
            dist,pred=shortest_path(self.graph,directed=False,indices=start,
                                    unweighted=True,return_predecessors=True)
            gain=convolve(self.weights,self.kernel,mode='constant',cval=0)[self.allowed]
            scores=gain/(dist+1)
            scores[(dist==0)|(dist>np.ceil(max(0,battery)/flying_cost-1e-9))]=-np.inf
            goal=int(np.argmax(scores))
            if not np.isfinite(scores[goal]) or gain[goal]<1e-12:
                return 4
            nodes=[goal]
            while nodes[-1]!=start:
                nodes.append(int(pred[nodes[-1]]))
            nodes.reverse()
            self.route=[DELTAS.index(tuple(self.cells[b]-self.cells[a])) for a,b in zip(nodes,nodes[1:])]
            self.plans+=1
        return self.route.pop(0)
