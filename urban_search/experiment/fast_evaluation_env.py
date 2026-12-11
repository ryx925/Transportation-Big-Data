"""Evaluation-only incremental cache of the original visible coverage union."""
import numpy as np
import adapter  # Initialize the preserved author components before urban10m.
from urban10m import UrbanDrone

class CachedVisibleDrone(UrbanDrone):
    def reset(self,rng=None):
        self._visible_union=None
        self._visible_count=0
        return super().reset(rng)

    @property
    def coverage_map(self):
        if getattr(self,'_visible_union',None) is None:
            h,w=self._world.size;rh,rw=map(lambda n:int(n)//2,self.fov)
            self._visible_union=np.zeros((h+2*rh,w+2*rw),np.uint8)
            self._visible_count=0
        path=self.flight_path.array
        fh,fw=map(int,self.fov);rh,rw=fh//2,fw//2
        for r,c in path[self._visible_count:]:
            r,c=int(r),int(c)
            self._visible_union[r:r+fh,c:c+fw]|=self._world.visibility[r,c].astype(np.uint8)*255
        self._visible_count=len(path)
        return self._visible_union[rh:-rh,rw:-rw]

def enable_fast_coverage(env):
    env.drone.__class__=CachedVisibleDrone
    env.drone._visible_union=None
    env.drone._visible_count=0
    return env

def verify():
    from adapter import UrbanSearchEnv
    a=UrbanSearchEnv(split='test');b=enable_fast_coverage(UrbanSearchEnv(split='test'))
    steps=0
    try:
        for i in (0,1,17):
            oa,ia=a.reset(seed=1234+i,options={'scenario_index':i})
            ob,ib=b.reset(seed=1234+i,options={'scenario_index':i})
            rng=np.random.default_rng(i)
            for j in range(750):
                for k in oa:assert np.array_equal(oa[k],ob[k]),(i,j,k)
                assert ia==ib,(i,j)
                assert np.array_equal(a.drone.coverage_map,b.drone.coverage_map)
                # A moving random walk includes revisits and avoids a test made only of collisions.
                valid=[x for x,d in enumerate(((-1,0),(0,1),(1,0),(0,-1)))
                       if a.drone._valid_new_position(a.drone.position.astype(int)+d)]
                action=int(rng.choice(valid)) if valid and j%7 else int(rng.integers(4))
                oa,ra,da,ta,ia=a.step(action);ob,rb,db,tb,ib=b.step(action)
                assert (ra,da,ta)==(rb,db,tb);steps+=1
                if da:break
        print('Coverage cache parity verified:',steps,'actions',flush=True)
    finally:a.close();b.close()

if __name__=='__main__':verify()
