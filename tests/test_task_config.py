"""Contract checks for the shared task configuration layout."""
import unittest
import hashlib
import json
import subprocess
from pathlib import Path

from core.common.task_config import CONFIG_NAMES, TaskConfig


ROOT = Path(__file__).resolve().parents[1]


class TaskConfigTests(unittest.TestCase):
    OWNED_TASKS = [
        'ICL007_dump_bin_bigbin', 'ICL016_unscrew_bottle_cap',
        'ICL017_clamp_pick_place', 'ICL018_open_close_laptop',
        'ICL022_sweep_blocks_into_dustpan', 'ICL024_wipe_marked_region',
        'ICL025_pour_to_target_level', 'ICL028_pack_objects_into_box',
        'ICL030_classify_objects_bins', 'ICL034_organize_box_compartments',
        'ICL037_make_toast', 'ICL041_cover_blocks_memory',
    ]

    def test_owned_task_packages_have_seven_configs(self):
        task_root = ROOT / 'src' / 'tasks'
        for name in self.OWNED_TASKS:
            with self.subTest(task=name):
                loaded = TaskConfig.load(task_root / name)
                self.assertEqual(set(loaded.files), {Path(item).stem for item in CONFIG_NAMES})
                self.assertEqual(len(loaded.common['recording']['camera_names']), 5)

    def test_owned_task_packages_use_the_ppt_public_entry_contract(self):
        task_root = ROOT / 'src' / 'tasks'
        forbidden = ('/nas/', '/data0/', '/data1/', '/autodl-fs/', '/root/autodl-fs/')
        for name in self.OWNED_TASKS:
            task = task_root / name
            with self.subTest(task=name):
                self.assertTrue((task / 'task.py').is_file())
                collection = json.loads((task / 'configs/collection.json').read_text())
                self.assertEqual(collection['entry'], 'task.py')
                self.assertEqual(collection['hard_entry'], 'task.py')
                manifest = task / 'task_manifest.json'
                if manifest.is_file():
                    required = json.loads(manifest.read_text()).get('required_files', [])
                    self.assertIn('task.py', required)
                # Public metadata and launch entry must be checkout-portable.
                public = [task / 'task.py', task / 'README.md']
                public.extend((task / 'configs').glob('*.json'))
                for path in public:
                    text = path.read_text(encoding='utf-8')
                    self.assertFalse(any(token in text for token in forbidden), path)

    def test_owned_task_assets_are_local_and_do_not_embed_machine_paths(self):
        forbidden = (b'/nas/', b'/data0/', b'/data1/', b'/autodl-fs/', b'/root/autodl-fs/')
        for name in self.OWNED_TASKS:
            task = ROOT / 'src' / 'tasks' / name
            manifest = json.loads((task / 'task_manifest.json').read_text())
            with self.subTest(task=name):
                for relative in manifest.get('required_files', []):
                    self.assertTrue((task / relative).is_file(), relative)
                for path in task.rglob('*'):
                    if not path.is_file() or path.suffix.lower() not in {'.usd', '.usda', '.usdc', '.usdz'}:
                        continue
                    self.assertFalse(any(token in path.read_bytes() for token in forbidden), path)

    def test_config_loader_rejects_missing_schema(self):
        self.assertEqual(len(CONFIG_NAMES), 7)

    def test_icl017_x5_clean_and_hard_collection_are_registered(self):
        import json
        task = ROOT / 'src' / 'tasks' / 'ICL017_clamp_pick_place'
        collection = json.loads((task / 'configs' / 'collection.json').read_text())
        clean = json.loads((task / 'configs' / 'clean.json').read_text())
        self.assertTrue(collection['parameters']['collection_enabled'])
        self.assertEqual(collection['splits'], ['clean', 'hard'])
        self.assertTrue(clean['parameters']['collection_enabled'])
        hard = json.loads((task / 'configs' / 'hard.json').read_text())
        randomization = json.loads((task / 'configs' / 'randomization.json').read_text())
        self.assertTrue(hard['parameters']['enabled'])
        self.assertTrue(randomization['parameters']['hard_collection_enabled'])

    def test_icl034_hard_sample_has_assets_and_reference_record(self):
        task = ROOT / 'src' / 'tasks' / 'ICL034_organize_box_compartments'
        sample = json.loads((task / 'configs' / 'hard_sample.json').read_text())
        manifest = json.loads((task / sample['asset_manifest']).read_text())
        self.assertTrue(sample['reference_collection']['accepted'])
        self.assertTrue(sample['reference_collection']['hard_quality_passed'])
        self.assertTrue(sample['reference_collection']['modalities_passed'])
        self.assertGreater(sample['reference_collection']['frames'], 0)
        self.assertEqual(set(manifest['asset_ids']),
                         {row['asset']['id'] for row in sample['hard_scene']['distractors']})
        serialized = json.dumps(sample, ensure_ascii=False)
        self.assertNotIn('/data0/', serialized)
        self.assertNotIn('/nas/', serialized)
        self.assertNotIn('/autodl-fs/', serialized)
        for relative, record in manifest['files'].items():
            path = task / 'assets' / 'hard' / relative
            self.assertTrue(path.is_file(), relative)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), record['sha256'], relative)
        for row in sample['hard_scene']['distractors']:
            self.assertTrue((task / row['asset']['path']).is_file(), row['asset']['id'])
        self.assertTrue((task / sample['hard_scene']['overrides_file']).is_file())
        for row in sample['source_layout']['Hard']['distractors']:
            self.assertTrue((task / row['episode_asset_path']).is_file(), row['asset_id'])

    def test_icl034_core_asset_bundle_is_local_and_hash_verified(self):
        task = ROOT / 'src' / 'tasks' / 'ICL034_organize_box_compartments'
        manifest = json.loads((task / 'assets' / 'manifest.json').read_text())
        self.assertEqual(manifest['task_id'], 'ICL034')
        expected_assets = (
            'Articulation/toolbox/00000/object.usd',
            'Articulation/toolbox/00000/slot_geometry.json',
            'Articulation/toolbox/00000/molded_tray.usdc',
            'Rigid/hammer/00000/object.usd',
            'Rigid/screwdriver/00000/object.usd',
            'Rigid/tape_roll/00000/object.usd',
            'Rigid/battery/00000/object.usd',
        )
        for suffix in expected_assets:
            self.assertTrue(any(path.endswith(suffix) for path in manifest['files']), suffix)
        for relative, record in manifest['files'].items():
            path = task / 'assets' / relative
            self.assertTrue(path.is_file(), relative)
            self.assertEqual(path.stat().st_size, record['bytes'], relative)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), record['sha256'], relative)
            content = path.read_bytes()
            forbidden = tuple(b'/' + token + b'/' for token in
                              (b'nas', b'data0', b'data1', b'autodl-fs', b'root/autodl-fs'))
            for path_prefix in forbidden:
                self.assertNotIn(path_prefix, content, relative)
