"""Meaningful contracts for source reuse, corridor constraints and data isolation."""
import hashlib
import json
import unittest
import numpy as np
from adapter import CorridorEnv, CorridorDrone, SOURCE, ROOT, geometry, load_split
from drone_grid_env.envs.drone import Drone
from drone_grid_env.envs.action import ActionSpace
from run import write_json


class Contracts(unittest.TestCase):
    def test_author_files_match_downloaded_repository(self):
        repo = ROOT.parents[1] / 'rl_drone_object_search'
        source = json.loads((SOURCE / 'vendor/AUTHOR_SOURCE.json').read_text())
        exceptions = set(source['modified_files'])
        for name, digest in source['original_file_sha256'].items():
            original = (repo / name).read_bytes().replace(b'\r\n', b'\n')
            self.assertEqual(hashlib.sha256(original).hexdigest(), digest, name)
            if name not in exceptions:
                self.assertEqual(original, (SOURCE / 'vendor' / name).read_bytes().replace(b'\r\n', b'\n'), name)

    def test_data_integrity_and_holdout(self):
        expected = json.loads((SOURCE / 'checksums_sha256.json').read_text())
        # The archive manifest is data, not instructions. Check only existing files.
        if isinstance(expected, dict):
            for name, digest in expected.items():
                f = SOURCE / name
                if f.is_file() and name.startswith(('data/', 'geography/')) and isinstance(digest, str):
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
                self.assertTrue(r in (0, 95) or c in (0, 95))
                self.assertTrue(road[r, c])
                self.assertIn([int(r), int(c)], portals)
                self.assertEqual(env.action_space.n, actions)
                self.assertEqual(obs['local_map'].shape, (3, 5, 5))
                self.assertEqual(obs['global_map'].shape, (3, 32, 32))
                self.assertTrue(env.observation_space.contains(obs))
                self.assertEqual(obs['local_map'][1, 2, 2], 0)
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
                if not (0 <= nr < 96 and 0 <= nc < 96) or allowed[nr, nc]:
                    continue
                env.drone._flight_path.reset()
                env.drone._flight_path.add(np.array([r, c], dtype=np.uint16))
                env.drone._coverage_map = env.drone._observation = None
                bat = env.drone.battery_level
                _, reward, _, _, _ = env.step(int(action))
                np.testing.assert_array_equal(env.drone.position, [r, c])
                self.assertEqual(reward, -1.)
                self.assertAlmostEqual(env.drone.battery_level, bat - .1)
                tested = True
                break
            if tested:
                break
        self.assertTrue(tested)
        env.close()

    def test_refined_grid_preserves_energy_per_metre_and_landing_cost(self):
        for mode in ('land', 'all_objects'):
            env = CorridorEnv(split='validation', stop_mode=mode)
            try:
                env.reset(seed=1234, options={'scenario_index': 0})
                config = env.drone.config
                self.assertEqual(config.initial_battery_level, 75)
                self.assertAlmostEqual(config.battery_usage_flying / 10, .2 / 20)
                self.assertAlmostEqual(config.battery_usage_landing, .2)
                # Find a valid neighbour and fly out/back: 20 m consumes 0.2.
                for action, delta in ActionSpace.get_actions_to_flight_map().items():
                    if env.drone._valid_new_position(env.drone.position.astype(int) + delta):
                        reverse = next(a for a, d in ActionSpace.get_actions_to_flight_map().items()
                                       if np.array_equal(d, -delta))
                        env.step(int(action))
                        env.step(int(reverse))
                        break
                self.assertEqual(env.drone.path_length, 2)
                self.assertAlmostEqual(env.drone.battery_level, 74.8)
                env.drone.land()
                self.assertAlmostEqual(env.drone.battery_level, 74.6)
            finally:
                env.close()

    def test_refined_grid_exhausts_battery_on_action_750(self):
        from compare_row_coverage import action_budget, finish_record, summarize
        self.assertEqual(action_budget(75, .2, .2), 375)
        self.assertEqual(action_budget(75, .1, .2), 750)
        env = CorridorEnv(split='validation', stop_mode='land')
        try:
            _, info = env.reset(seed=1234, options={'scenario_index': 0})
            curve = [info['cwp']]
            self.assertEqual(env.drone.position.tolist(), [72, 0])
            # Repeated westward boundary attempts spend energy without detection work.
            for step in range(1, 751):
                _, _, done, truncated, info = env.step(0)
                curve.append(info['cwp'])
                self.assertEqual(done, step == 750, step)
                self.assertFalse(truncated)
            self.assertLessEqual(env.drone.battery_level, 0)
            self.assertAlmostEqual(env.drone.battery_level, 0)
            record = finish_record(env, 0, 750, 750, curve, [0]*750)
            self.assertEqual(len(record['curve']), 751)
            self.assertAlmostEqual(summarize([record])['found_at_750']['mean'], info['cwp'])
            # Early LAND must also produce the full comparison horizon.
            _, info = env.reset(seed=1234, options={'scenario_index': 0})
            initial = info['cwp']
            _, _, done, _, info = env.step(4)
            self.assertTrue(done)
            record = finish_record(env, 0, 1, 0, [initial, info['cwp']], [4])
            self.assertEqual(len(record['curve']), 751)
            self.assertEqual(record['curve'][-1], info['cwp'])
        finally:
            env.close()

    def test_reset_coverage_and_reproducibility(self):
        env = CorridorEnv(split='validation')
        first, _ = env.reset(seed=888)
        env.drone._coverage_map = np.full((96, 96), 255, np.uint8)
        again, _ = env.reset(seed=888)
        for key in first:
            np.testing.assert_array_equal(first[key], again[key])
        self.assertLess(np.count_nonzero(env.drone.coverage_map), 26)
        _, _, done, truncated, _ = env.step(4)
        self.assertTrue(done)
        self.assertFalse(truncated)
        env.close()


    def test_new_geometry_matches_road_surface_and_five_ring_buffer(self):
        from scipy.ndimage import distance_transform_cdt
        fraction, road, allowed, _ = geometry()
        self.assertEqual(fraction.shape, (96, 96))
        original = np.load(SOURCE / 'data/road_fraction.npy')
        np.testing.assert_allclose(fraction.reshape(48, 2, 48, 2).mean(axis=(1, 3)),
                                   original, atol=1e-6)
        np.testing.assert_array_equal(allowed, distance_transform_cdt(~road, metric='chessboard') <= 5)


if __name__ == '__main__':
    fraction, road, allowed, portals = geometry()
    write_json(ROOT / 'geometry.json', {'grid': [96, 96], 'cell_m': 10, 'fov_cells': 5,
        'road_cells': int(road.sum()), 'allowed_cells': int(allowed.sum()),
        'buffer_only_cells': int((allowed & ~road).sum()), 'portal_centers_rc': portals,
        'buffer': 'five 3x3 morphological dilations, clipped to map; four-connected',
        'start': 'uniform choice among portal segment centers; author IN_START_ZONE'})
    np.savez_compressed(ROOT / 'corridor_masks.npz', road=road, flight_allowed=allowed)
    unittest.main(verbosity=2)
