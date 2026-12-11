"""Check coverage guarantees and geometric constraints, independent of disease."""
import unittest
import numpy as np
from row_coverage import RowCoveragePlanner, path_actions, DELTAS


class CoverageTests(unittest.TestCase):
    def check_route(self, planner, start):
        plan = planner.plan(start)
        path = np.array(plan['path_rc'])
        self.assertEqual(tuple(path[0]), tuple(start))
        self.assertTrue(planner.allowed[path[:, 0], path[:, 1]].all())
        covered = np.zeros_like(planner.allowed)
        for cell in path:
            planner.mark(covered, cell)
        self.assertTrue(covered[planner.target].all())
        self.assertEqual(plan['movement_steps'], min(plan['candidate_lengths']))
        actions = path_actions(path)
        reconstructed = [tuple(start)]
        for a in actions:
            reconstructed.append(tuple(np.array(reconstructed[-1]) + DELTAS[a]))
        self.assertEqual(reconstructed, plan['path_rc'])
        return plan

    def test_open_square_uses_fov_not_dense_one_cell_rows(self):
        mask = np.ones((48, 48), bool)
        p = RowCoveragePlanner(mask, mask, fov=11)
        plan = self.check_route(p, (0, 0))
        self.assertLess(plan['movement_steps'], 350)
        self.assertEqual(sorted(plan['swath_centers']), [5, 16, 27, 38, 42])

    def test_actual_corridor_all_entrances_and_reproducibility(self):
        from adapter import geometry
        _, road, allowed, starts = geometry()
        p = RowCoveragePlanner(allowed, road)
        for start in starts:
            a = self.check_route(p, start)
            self.assertEqual(a, p.plan(start))

    def test_irregular_narrow_geometry_stays_connected(self):
        mask = np.zeros((48, 48), bool)
        mask[1:47, 3] = True
        mask[44, 3:45] = True
        mask[20, 3:33] = True
        mask[2:21, 32] = True
        self.check_route(RowCoveragePlanner(mask, mask), (1, 3))

    def test_impossible_connector_rejected(self):
        mask = np.zeros((48, 48), bool)
        mask[0, 0] = mask[-1, -1] = True
        p = RowCoveragePlanner(mask, mask)
        with self.assertRaises(ValueError):
            p.connect((0, 0), (47, 47))


if __name__ == '__main__':
    unittest.main()
