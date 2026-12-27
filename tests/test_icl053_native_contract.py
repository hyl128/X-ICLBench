"""SDK inheritance and standard launcher contract regressions for ICL053."""
import json
import io
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tasks.ICL053_put_object_cabinet.native.tools import icl053_task_env
from tasks.ICL053_put_object_cabinet.native.common.recording import CabinetModalities
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT/'src/tasks/ICL053_put_object_cabinet'


class NativeContractTests(unittest.TestCase):
    def test_sdk_task_base_constructor_and_scene_hooks_are_used(self):
        events=[]
        class Model:
            def __init__(self, **values):self.__dict__.update(values)
            def replace(self, **values):return Model(**{**vars(self),**values})
        class TaskEnv:
            def __init__(self, config, app, **kwargs):
                events.append(('base_init',app))
                self._interactiveSceneCfg=SimpleNamespace(**{f'robot{i}':Model(init_state=Model(joint_pos={'joint1':0})) for i in range(2)})
                self.scene_manager=SimpleNamespace(layout_manager=SimpleNamespace(set_saved_layout=Mock()))
            def _setup_scene(self,sim):events.append(('base_setup',sim))
            def _post_setup_scene(self,sim):events.append(('base_post',sim))
        module=ModuleType('env.environment.task_env')
        module.TaskEnv=TaskEnv
        collector=SimpleNamespace(ROB={'init_joint_pos':None,'arms':{
            'left':{'base_pos':[-.3,-.45,.765],'base_quat_wxyz':[.707,0,0,.707]},
            'right':{'base_pos':[.3,-.45,.765],'base_quat_wxyz':[.707,0,0,.707]}}},
            CAM={'wrist':{'pos':[0,0,.001],'rotate_xyz_deg':[80,0,-90],
                'resolution':[640,480],'focal_length_mm':13,'horizontal_aperture_mm':20.955,
                'vertical_aperture_mm':15.71625,'clipping_range_m':[.0001,10],'mount_link':'camera'}},
            spawn_scene=lambda sim:events.append(('task_scene',sim)),
            bundle=SimpleNamespace(files={'scene':{'instruction':'Open and close the drawer.'}}))
        cfg=SimpleNamespace(camera={f'cam_{s}_wrist':SimpleNamespace(camera=SimpleNamespace()) for s in ['left','right']})
        with patch.dict('sys.modules',{'env.environment.task_env':module}), patch.object(icl053_task_env,'register_camera_type'):
            cls=icl053_task_env.make_icl053_task_class(collector)
            self.assertTrue(issubclass(cls,TaskEnv))
            instance=cls(cfg,'application')
            instance._setup_scene('simulation')
            instance._post_setup_scene('simulation')
        self.assertEqual(events,[('base_init','application'),('base_setup','simulation'),('task_scene','simulation'),('base_post','simulation')])
        self.assertEqual(cfg.camera['cam_left_wrist'].camera.mount_link,'robot0/camera')
        self.assertEqual(instance.gen_instruction(0),['Open and close the drawer.'])

    def test_standard_manifest_covers_all_frozen_inputs(self):
        manifest=json.loads((TASK/'task_manifest.json').read_text())
        for split in ['clean','hard']:
            for slot in range(75):
                command=[s.format(gpu=0,seed=42,episode=slot,episode_03d=f'{slot:03d}',batch_seed=42,output='/tmp/preview') for s in manifest['runner'][split]]
                self.assertTrue((TASK/command[0]).is_file())
                layout=command[command.index('--layout-file')+1]
                self.assertTrue((TASK/layout).is_file(),layout)
                self.assertEqual('--hard' in command,split=='hard')

    def test_manifest_layout_file_preserves_clean_episode_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder)/'uncreated'
            layout=TASK/'assets/layouts/clean/episode_005.yml'
            result=subprocess.run([sys.executable,str(TASK/'native/tools/collect_icl053.py'),
                '--render-gpu','0','--output-dir',str(output),'--layout-file',str(layout),
                '--prepare-only'],check=True,capture_output=True,text=True)
            report=json.loads(result.stdout)
            self.assertEqual(report['layout_episode'],5)
            self.assertEqual(Path(report['config']),layout)
            self.assertFalse(output.exists())

    def test_shared_frame_callback_uses_each_sources_physics_clock(self):
        for dt in [.004,1/240]:
            with self.subTest(dt=dt):
                episode=SimpleNamespace(PHYSICS_DT=dt,steps=80,frame_state=lambda:('robots','matrices'),
                    modalities=Mock(),video_index=io.StringIO(),cap={},
                    recorder=SimpleNamespace(_previous_frame=np.zeros((2,2,3),dtype=np.uint8)))
                writer=CabinetModalities(episode)
                writer.record_frame(10,{})
                self.assertAlmostEqual(episode.modalities.append.call_args.args[0],80*dt)
                self.assertAlmostEqual(json.loads(episode.video_index.getvalue())['timestamp'],80*dt)

if __name__=='__main__':unittest.main()
