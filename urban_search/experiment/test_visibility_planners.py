"""Geometry regressions for both urban visibility window sizes."""
import json, unittest
from pathlib import Path
import numpy as np
import adapter
from urban_planners import VisibleRowPlanner, path_actions

ROOT=Path(__file__).resolve().parents[2]

class VisibilityPlanners(unittest.TestCase):
    def test_both_window_footprints_match_lookup(self):
        for name in ('urban_density10_20_20261101','urban_10m_fov5_density10_20'):
            folder=ROOT/'urban_search/datasets'/name
            road=np.load(folder/'data/road_fraction.npy')>0
            allowed=~np.load(folder/'data/no_fly_mask.npy')
            visibility=np.load(folder/'data/visibility_lookup.npy')
            planner=VisibleRowPlanner(allowed,road,visibility)
            self.assertEqual(planner.fov,visibility.shape[-1])
            for r,c in np.argwhere(allowed):
                actual=np.zeros_like(road);planner.mark(actual,(r,c));k=planner.radius
                padded=np.zeros((road.shape[0]+2*k,road.shape[1]+2*k),bool)
                padded[r:r+planner.fov,c:c+planner.fov]=visibility[r,c]
                np.testing.assert_array_equal(actual,padded[k:-k,k:-k])

    def test_existing_10m_routes_unchanged(self):
        folder=ROOT/'urban_search/datasets/urban_10m_fov5_density10_20'
        road=np.load(folder/'data/road_fraction.npy')>0
        allowed=~np.load(folder/'data/no_fly_mask.npy')
        planner=VisibleRowPlanner(allowed,road,np.load(folder/'data/visibility_lookup.npy'))
        previous=json.loads((ROOT/'results/grid_refinement_20261211/urban_row/routes.json').read_text())
        for start in json.loads((folder/'geography/metadata.json').read_text())['starts_rc']:
            self.assertEqual(path_actions(planner.plan(tuple(start))['path_rc'])+[4],previous[str(tuple(start))])

if __name__=='__main__':unittest.main()
