"""Meaningful contracts for source reuse, corridor constraints and data isolation."""
import hashlib
import json
import unittest
import numpy as np
from adapter import CorridorEnv, CorridorDrone, DATASET, ROOT, geometry, load_split
from drone_grid_env.envs.drone import Drone
from drone_grid_env.envs.action import ActionSpace
from run import write_json


class Contracts(unittest.TestCase):
    def test_author_files_match_downloaded_repository(self):
        repo = ROOT.parents[1] / 'rl_drone_object_search'
        source = json.loads((DATASET / 'vendor/AUTHOR_SOURCE.json').read_text())
        exceptions = set(source['modified_files'])
        for name, digest in source['original_file_sha256'].items():
            original = (repo / name).read_bytes().replace(b'\r\n', b'\n')
            self.assertEqual(hashlib.sha256(original).hexdigest(), digest, name)
            if name not in exceptions:
                self.assertEqual(original, (DATASET / 'vendor' / name).read_bytes(), name)

    def test_data_integrity_and_holdout(self):
        expected = json.loads((DATASET / 'checksums_sha256.json').read_text())
        # The archive manifest is data, not instructions. Check only existing files.
        if isinstance(expected, dict):
            for name, digest in expected.items():
                f = DATASET / name
                if f.is_file() and isinstance(digest, str):
                    self.assertEqual(hashlib.sha256(f.read_bytes()).hexdigest(), digest, name)
        hashes = []
        _, road, allowed, _ = geometry()
        for split in ('train', 'validation', 'test'):
            z = load_split(split)
            objects = z['object_maps']
            self.assertFalse(np.any(objects[:, ~road]))
            self.assertFalse(np.any(objects[:, ~allowed]))
            hashes.append({hashlib.sha256(m.tobytes()).digest() for m in objects})
        for i in range(3):
            for j in range(i):
                self.assertFalse(hashes[i] & hashes[j])

    def test_entrances_and_observation(self):
        from stable_baselines3.common.env_checker import check_env
        _, road, allowed, portals = geometry()
        for mode, actions in [('land', 5), ('all_objects', 4)]:
            env = CorridorEnv(split='validation', stop_mode=mode)
            check_env(env, warn=True)
            for seed in range(20):
                obs, info = env.reset(seed=seed)
                r, c = env.drone.position
                self.assertTrue(r in (0, 47) or c in (0, 47))
                self.assertTrue(road[r, c])
                self.assertIn([int(r), int(c)], portals)
                self.assertEqual(env.action_space.n, actions)
                self.assertEqual(obs['local_map'].shape, (3, 11, 11))
                self.assertEqual(obs['global_map'].shape, (3, 32, 32))
                self.assertTrue(env.observation_space.contains(obs))
                self.assertEqual(obs['local_map'][1, 5, 5], 0)
                np.testing.assert_array_equal(env.world.no_fly_zone_map, ~allowed)
            env.close()

    def test_invalid_moves_are_blocked_penalized_and_use_battery(self):
        env = CorridorEnv(split='validation', stop_mode='land')
        env.reset(seed=8)
        _, _, allowed, _ = geometry()
        tested = False
        for r, c in np.argwhere(allowed):
            for action, delta in ActionSpace.get_actions_to_flight_map().items():
                nr, nc = np.array([r, c]) + delta
                if not (0 <= nr < 48 and 0 <= nc < 48) or allowed[nr, nc]:
                    continue
                env.drone._flight_path.reset()
                env.drone._flight_path.add(np.array([r, c], dtype=np.uint16))
                env.drone._coverage_map = env.drone._observation = None
                bat = env.drone.battery_level
                _, reward, _, _, _ = env.step(int(action))
                np.testing.assert_array_equal(env.drone.position, [r, c])
                self.assertEqual(reward, -1.)
                self.assertAlmostEqual(env.drone.battery_level, bat - .2)
                tested = True
                break
            if tested:
                break
        self.assertTrue(tested)
        env.close()

    def test_reset_coverage_and_reproducibility(self):
        env = CorridorEnv(split='validation')
        first, _ = env.reset(seed=888)
        env.drone._coverage_map = np.full((48, 48), 255, np.uint8)
        again, _ = env.reset(seed=888)
        for key in first:
            np.testing.assert_array_equal(first[key], again[key])
        self.assertLess(np.count_nonzero(env.drone.coverage_map), 2304)
        _, _, done, truncated, _ = env.step(4)
        self.assertTrue(done)
        self.assertFalse(truncated)
        env.close()


if __name__ == '__main__':
    fraction, road, allowed, portals = geometry()
    write_json(ROOT / 'geometry.json', {'grid': [48, 48], 'cell_m': 20,
        'road_cells': int(road.sum()), 'allowed_cells': int(allowed.sum()),
        'buffer_only_cells': int((allowed & ~road).sum()), 'portal_centers_rc': portals,
        'buffer': 'one 3x3 morphological dilation, clipped to map; four-connected',
        'start': 'uniform choice among portal segment centers; author IN_START_ZONE'})
    np.savez_compressed(ROOT / 'corridor_masks.npz', road=road, flight_allowed=allowed)
    unittest.main(verbosity=2)
