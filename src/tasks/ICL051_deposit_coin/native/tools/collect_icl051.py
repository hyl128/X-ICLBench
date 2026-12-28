"""Single & persistent-batch Clean/Hard Isaac Sim collector for ICL051_deposit_coin."""
from __future__ import annotations

def _bootstrap_portable_paths():
    import os as _os, sys as _sys
    from pathlib import Path as _Path
    _task_root = _Path(__file__).resolve().parents[2]
    _native_root = _Path(__file__).resolve().parents[1]
    _repo_src = _task_root.parents[1]
    for _p in (str(_native_root), str(_repo_src)):
        if _p not in _sys.path:
            _sys.path.insert(0, _p)
    _os.environ.setdefault("XICLBENCH_TASK_ROOT", str(_task_root))
    if "ROBODOJO_ROOT" in _os.environ:
        _os.environ.setdefault("ROBODOJO_ASSET_ROOT", str(_Path(_os.environ["ROBODOJO_ROOT"]) / "Assets"))
        _os.environ.setdefault("ROBODOJO_ISAACLAB_ROOT", str(_Path(_os.environ["ROBODOJO_ROOT"]) / "third_party/IsaacLab"))
    _os.environ.setdefault("ROBODOJO_CLUTTER_CATALOG", str(_repo_src / "assets/shared/distractors/unified/catalog.json"))

_bootstrap_portable_paths()

import argparse
import copy
import json
import os
import shutil
import sys
import traceback
from collections import deque
from pathlib import Path

os.environ.setdefault("SETUPTOOLS_SCM_PRETEND_VERSION", "0.0.0")

TASK_ROOT = Path(__file__).resolve().parents[2]
TASK_NAME = "ICL051_deposit_coin"
DEFAULT_POOL = TASK_ROOT / "assets" / "hard_clutter_pool.json"
TABLE_BOUNDS_XY = [-0.70, -0.60, 0.70, 0.50]
PROTECTED_REGIONS = [[-0.28, -0.34, 0.28, -0.02], [-0.42, -0.54, -0.18, -0.34], [0.18, -0.54, 0.42, -0.34]]


def _run_one_episode(args, output: Path, layout: dict, gpu_selection: dict | None, session) -> dict:
    from common.hard_adapter import episode_hard_spec
    from common.twin_runtime import (
        SCHEMA_VERSION,
        TABLETOP_Z,
        TwinModalities,
        TwinSession,
        bootstrap_isaac_paths,
        collect_scene_objects,
        check_arms_at_origin,
        fatal_runtime_error,
        launch_kit_app,
        reset_scene_poses,
        step_sim,
        validate_episode_modalities,
    )
    from tools.icl051_expert import run_icl051_expert
    from tools.icl051_layout import official_layout
    from tools.icl051_success import evaluate_deposit

    output.mkdir(parents=True, exist_ok=True)
    last_stage = "entered"

    def mark(stage: str):
        nonlocal last_stage
        last_stage = stage
        print(f"[ICL051] {stage}", flush=True)

    repo = bootstrap_isaac_paths(args.robodojo_root)
    owns_session = session is None
    session = session or TwinSession()
    if session.broken:
        raise RuntimeError("Persistent TwinSession is unhealthy")

    from shared_runtime.native_curobo import NativeCuroboBackend
    from shared_runtime.native_x5 import NativeJointView, NativeX5Arm, numpy_value
    from shared_runtime.official_environment import load_official_config
    from shared_runtime.official_scene import create_official_scene
    from shared_runtime.render_sync import configure_render_sync, render_sync_diagnostics
    from common.twin_runtime import persistent_recorder_type
    RGBVideoRecorder = persistent_recorder_type()

    class _ICL051CuroboBackend(NativeCuroboBackend):
        def exclude_obstacle(self, name, carried, phase):
            exempt = getattr(self.env, "curobo_exempt_labels", set())
            return name == carried or name in exempt

    incoming = official_layout(layout)
    (output / "layout.json").write_text(json.dumps({"source_session": layout.get("source_session"), "source_video": layout.get("source_video"), "episode_index": layout.get("episode_index"), "human_alignment": layout.get("human_alignment"), "source": layout, "native": incoming}, indent=2) + "\n")
    (output / "seed.json").write_text(json.dumps({"seed": args.seed, "slot": args.hard_episode_index}, indent=2) + "\n")

    result = {
        "task": TASK_NAME,
        "seed": int(args.seed),
        "hard": bool(args.hard),
        "success": False,
        "failure_reasons": [],
        "planner_backend": "shared_runtime.NativeCuroboBackend",
    }

    recorder = writer = stream = frame_index = None
    try:
        if session.app is None:
            mark("kit_launch")
            session.app = launch_kit_app(repo, args.render_gpu, gpu_selection=gpu_selection)
            mark("kit_ready")

        logical_gpu = int(gpu_selection["cuda_gpu"]) if gpu_selection else int(args.render_gpu)
        if session.env is None:
            mark("create_official_scene")
            cfg = load_official_config(repo, "deposit_coin", logical_gpu, args.seed, capture_depth=True)
            configure_render_sync(cfg)
            from task.RoboDojo.tasks.deposit_coin import deposit_coin as OfficialDepositCoinTask
            env, cfg, visuals = create_official_scene(
                repo,
                "deposit_coin",
                logical_gpu,
                args.seed,
                session.app,
                incoming,
                native_config=cfg,
                task_factory=OfficialDepositCoinTask,
                capture_depth=True,
            )
            session.env, session.cfg, session.visuals = env, cfg, visuals
            session.layout = copy.deepcopy(incoming)
            result["scene_reset"] = {"mode": "initial_creation"}
        else:
            env, cfg, visuals = session.env, session.cfg, copy.deepcopy(session.visuals)
            if args.hard:
                from shared_runtime.hard_scene import clear_hard_scene
                clear_hard_scene(env)
            result["scene_reset"] = reset_scene_poses(
                env, session.layout, incoming, session.episode.all_live_objects, args.seed
            )
            session.layout = copy.deepcopy(incoming)
            mark("pose_only_reset_done")

        if args.hard:
            from shared_runtime.hard_scene import apply_hard_scene
            hspec = episode_hard_spec(args.clutter_pool, args.hard_episode_index, args.hard_batch_seed)
            hard_meta = apply_hard_scene(
                env,
                output,
                args.seed,
                episode_index=args.hard_episode_index,
                batch_seed=args.hard_batch_seed,
                config=hspec["config"],
                table_bounds_xy=TABLE_BOUNDS_XY,
                tabletop_z=TABLETOP_Z,
                protected_regions=PROTECTED_REGIONS,
            )
            visuals = dict(visuals, hard_scene=hard_meta)
            result.update(
                hard_scene=hard_meta,
                hard_episode_index=args.hard_episode_index,
                dataset_split=hspec["split"],
                lighting_color=hspec["lighting"]["color_name"],
            )

        result["render_sync"] = render_sync_diagnostics(env)
        manager = env.robot_manager
        manager.set_origin_endpose()
        manager.set_robot_init_state()
        env.reward_manager.init_state()
        env.run_reward()
        physics_dt = float(cfg.sim.dt)
        robots = [NativeJointView(k) for k in manager.robot_key]

        class _Episode:
            pass

        ep = session.episode or _Episode()
        ep.native_env = env
        ep.manager = manager
        ep.robots = robots
        ep.repo = repo
        ep.physics_dt = physics_dt
        ep.result = result
        ep.layout = layout
        ep.active_block = None
        ep.curobo_exempt_labels = set()
        ep.output_dir = output
        ep.args = copy.copy(args)
        ep.args.output_dir = output
        ep.pending_controls = {}
        ep.stage = env.scene_manager.stage
        from omegaconf import OmegaConf
        ep.configs = OmegaConf.to_container(cfg.robot.robots, resolve=True)

        if session.episode is None:
            ep.arms = [NativeX5Arm(ep, i) for i in range(len(robots))]
        for arm in ep.arms:
            q = arm.robot.get_joint_positions()
            arm.command(q[arm.arm], float(q[arm.grip[0]]))

        rigid_objs, geom_objs, all_objs = collect_scene_objects(env)
        # Sync layout_manager instance types with actual SceneManager collection for official RewardManager
        _lm = env.scene_manager.layout_manager
        _lm_types = _lm.instance_type_by_env[0]
        _geom_meta = _lm.object_records_by_type["Geometry"].metadata_by_env[0]
        _rigid_meta = _lm.object_records_by_type["Rigid"].metadata_by_env[0]
        for _inst_name in env.scene_manager._rigid_and_dynamic_objects[0].keys():
            if _lm_types.get(_inst_name) == "geometry":
                _lm_types[_inst_name] = "rigid"
                if _inst_name in _geom_meta and _inst_name not in _rigid_meta:
                    _rigid_meta[_inst_name] = _geom_meta[_inst_name]
        ep.native_objects = rigid_objs
        ep.all_live_objects = all_objs

        if session.episode is None:
            mark("init_curobo_backend")
            ep.curobo_backend = _ICL051CuroboBackend(ep)
            session.episode = ep
        else:
            ep.curobo_backend.scene(0, None)

        frame_index = (output / "video_frames.jsonl").open("w")
        stream = (output / "trajectory.jsonl").open("w")
        ep.video_index = frame_index
        ep.trajectory = stream
        ep.step_count = 0
        ep.frame_count = 0
        ep.stability_samples = deque(maxlen=60)

        def snapshot():
            co = all_objs["coin0"]
            bo = all_objs["piggy_bank"]
            return {
                "coin0": {
                    "pos": numpy_value(co.get_world_pose()[0]).reshape(3).tolist(),
                    "quat_wxyz": numpy_value(co.get_world_pose()[1]).reshape(4).tolist(),
                    "lin_vel": numpy_value(co.get_linear_velocity()).reshape(3).tolist(),
                },
                "piggy_bank": {
                    "pos": numpy_value(bo.get_world_pose()[0]).reshape(3).tolist(),
                    "quat_wxyz": numpy_value(bo.get_world_pose()[1]).reshape(4).tolist(),
                },
                "joints_rad": [a.robot.get_joint_positions()[a.arm].tolist() for a in ep.arms],
                "fingers_m": [a.robot.get_joint_positions()[a.grip].tolist() for a in ep.arms],
            }

        ep.snapshot = snapshot
        writer = TwinModalities(ep)
        recorder = RGBVideoRecorder(
            env,
            output / "video.mp4",
            camera_name="cam_head",
            fps=30,
            every_steps=1,
            all_cameras=True,
            include_third_person=True,
            episode_writer=writer,
        )
        writer.camera_videos = recorder.camera_videos
        writer.configure()
        recorder.warmup(render_frames=10)
        mark("cameras_ready")

        for _ in range(max(1, int(round(0.5 / physics_dt)))):
            step_sim(ep, recorder)
        origin_joints = [a.robot.get_joint_positions()[a.arm].copy() for a in ep.arms]

        result["expert"] = run_icl051_expert(ep, recorder, all_objs, all_objs, layout, origin_joints, mark)

        # Official RoboDojo RewardManager evaluation + strict cavity check
        origin_ok = check_arms_at_origin(ep, origin_joints)
        rm_ok = False
        try:
            env.reward_manager.step()
            rm_res = env.reward_manager.get_reward()
            rm_ok = bool(rm_res[0]) if hasattr(rm_res, "__len__") else bool(rm_res)
        except Exception as rm_exc:
            result["official_reward_error"] = str(rm_exc)

        final_snap = snapshot()
        contract = evaluate_deposit(
            final_snap["coin0"],
            final_snap["piggy_bank"],
            layout,
            robot_back_to_origin=origin_ok,
            official_reward_ok=rm_ok,
        )
        ok = bool(contract["success"])

        result.update(
            success=ok,
            failure_reasons=contract["failure_reasons"],
            success_contract=contract,
            physics_dt_s=physics_dt,
            steps_completed=ep.step_count,
            video_frames=recorder.frame_count,
            camera_videos=recorder.camera_videos,
            visual_overrides=visuals,
            dataset_schema_version=SCHEMA_VERSION,
        )
        writer.close()
        recorder.close()
        recorder = None
        frame_index.close()
        frame_index = None
        stream.close()
        stream = None

        mod_check = validate_episode_modalities(output, result)
        result["modality_validation"] = mod_check
        (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        (output / "acceptance.json").write_text(json.dumps({
            "task": TASK_NAME,
            "seed": args.seed,
            "hard": args.hard,
            "slot": args.hard_episode_index,
            "success": ok,
            "video_frames": result["video_frames"],
            "modality_ok": mod_check["ok"],
        }, indent=2) + "\n")
        mark(f"EPISODE DONE success={ok} frames={result['video_frames']}")
        return result
    except BaseException as exc:
        detail = traceback.format_exc()
        result.update(
            success=False,
            failure_stage=last_stage,
            failure_reasons=[f"{type(exc).__name__}: {exc}"],
            traceback=detail,
        )
        (output / "runtime_exception.log").write_text(detail)
        (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"[ICL051 ERROR] stage={last_stage}: {exc}", file=sys.stderr, flush=True)
        if fatal_runtime_error(exc) or session.episode is None:
            session.broken = True
        raise
    finally:
        if writer is not None and not writer.closed:
            try:
                writer.close()
            except Exception:
                pass
        for h in (stream, frame_index, recorder):
            if h is not None:
                try:
                    h.close()
                except Exception:
                    pass
        if owns_session:
            session.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=51000)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--max-attempts", type=int, default=None)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--render-gpu", type=int, default=0)
    p.add_argument("--robodojo-root", type=Path, default=None)
    p.add_argument("--run-isaac", action="store_true")
    p.add_argument("--hard", action="store_true")
    p.add_argument("--hard-batch-seed", type=int, default=51000)
    p.add_argument("--hard-episode-index", type=int, default=0)
    p.add_argument("--clutter-pool", type=Path, default=DEFAULT_POOL)
    p.add_argument("--layout-file", type=Path, default=None)
    p.add_argument("--human-layout-dir", type=Path, default=None)
    args = p.parse_args()

    from tools.icl051_layout import preflight_check, sample

    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    batch = args.count > 1
    max_attempts = args.max_attempts or max(args.count * 2, args.count + 5)

    if not args.run_isaac:
        for i in range(args.count):
            lay = sample(args.seed + i)
            chk = preflight_check(lay)
            print(f"[PREFLIGHT PASS] seed={args.seed + i} dist={chk['stand_bank_dist_m']}m")
        return

    from common.hard_adapter import prepare_hard_batch
    from common.twin_runtime import TwinSession
    from shared_runtime.gpu_identity import resolve_gpu_selection

    if args.hard:
        prepare_hard_batch(
            out, TASK_NAME, args.hard_batch_seed, args.seed, args.clutter_pool,
            episode_index=args.hard_episode_index, count=args.count,
        )
        args.clutter_pool = out / "clutter_pool.json"

    if args.human_layout_dir is not None:
        gpu_selection = resolve_gpu_selection(args.render_gpu)
        session = TwinSession()
        accepted, attempts = [], []
        try:
            for ep_idx in range(args.count):
                lf = args.human_layout_dir / f"episode_{ep_idx:03d}.json"
                layout = json.loads(os.path.expandvars(lf.read_text()))
                src_sid = layout.get("source_session", f"session_{ep_idx:03d}")
                ep_dir = out / f"episode_{ep_idx:03d}"
                rp = ep_dir / "result.json"
                ap = ep_dir / "acceptance.json"
                if rp.is_file() and ap.is_file():
                    prev = json.loads(rp.read_text())
                    if prev.get("success"):
                        rec = {"attempt": 0, "seed": int(prev["seed"]), "slot": ep_idx, "source_session": src_sid, "directory": str(ep_dir), "success": True}
                        accepted.append(rec)
                        print(f"[ICL051 HUMAN] ep={ep_idx:02d} ({src_sid}) SKIP (already accepted)", flush=True)
                        continue
                ep_ok = False
                for retry in range(3):
                    ep_args = copy.copy(args)
                    ep_args.seed = int(layout.get("seed", args.seed + ep_idx)) + retry * 1000
                    ep_args.hard_episode_index = ep_idx
                    preflight_check(layout)
                    try:
                        res = _run_one_episode(ep_args, ep_dir, layout, gpu_selection, session)
                        ok = bool(res.get("success"))
                    except Exception as exc:
                        ok = False
                        attempts.append({"episode_index": ep_idx, "retry": retry, "source_session": src_sid, "success": False, "error": str(exc)})
                        if session.broken:
                            session.close()
                            session = TwinSession()
                        continue
                    rec = {"attempt": retry, "seed": ep_args.seed, "slot": ep_idx, "source_session": src_sid, "directory": str(ep_dir), "success": ok}
                    attempts.append(rec)
                    if ok:
                        accepted.append(rec)
                        ep_ok = True
                        break
                if not ep_ok and ep_dir.exists():
                    fdir = out / "_failed" / f"episode_{ep_idx:03d}"
                    fdir.parent.mkdir(parents=True, exist_ok=True)
                    if fdir.exists():
                        shutil.rmtree(fdir)
                    shutil.move(str(ep_dir), str(fdir))
                (out / "batch_result.json").write_text(json.dumps({
                    "task": TASK_NAME, "mode": "clean_human_1to1", "hard": False, "target_count": args.count,
                    "accepted_count": len(accepted), "success": len(accepted) >= args.count,
                    "accepted": accepted, "attempts": attempts,
                }, indent=2) + "\n")
        finally:
            session.close()
        print(f"[ICL051 HUMAN BATCH DONE] accepted={len(accepted)}/{args.count}", flush=True)
        sys.exit(0 if len(accepted) >= args.count else 1)

    gpu_selection = resolve_gpu_selection(args.render_gpu)
    session = TwinSession()
    accepted, attempts = [], []
    try:
        for attempt_idx in range(max_attempts):
            if len(accepted) >= args.count:
                break
            slot = args.hard_episode_index + len(accepted) if args.hard else len(accepted)
            ep_seed = args.seed + attempt_idx
            ep_dir = out / f"episode_{attempt_idx:03d}" if batch else out
            ep_args = copy.copy(args)
            ep_args.seed = ep_seed
            ep_args.hard_episode_index = slot
            if args.layout_file is not None:
                layout = json.loads(os.path.expandvars(args.layout_file.read_text()))
                ep_seed = int(layout.get("seed", ep_seed))
                ep_args.seed = ep_seed
            elif args.human_layout_dir is not None:
                lf = args.human_layout_dir / f"episode_{len(accepted):03d}.json"
                layout = json.loads(os.path.expandvars(lf.read_text()))
                ep_seed = int(layout.get("seed", ep_seed))
                ep_args.seed = ep_seed
                ep_dir = out / f"episode_{len(accepted):03d}" if batch else out
            else:
                layout = sample(ep_seed)
            preflight_check(layout)
            try:
                res = _run_one_episode(ep_args, ep_dir, layout, gpu_selection, session)
            except Exception as exc:
                attempts.append({"attempt": attempt_idx, "seed": ep_seed, "slot": slot, "success": False, "error": str(exc)})
                if session.broken:
                    break
                continue
            ok = bool(res.get("success"))
            rec = {"attempt": attempt_idx, "seed": ep_seed, "slot": slot, "directory": str(ep_dir), "success": ok}
            attempts.append(rec)
            if ok:
                accepted.append(rec)
            (out / "batch_result.json").write_text(json.dumps({
                "task": TASK_NAME, "hard": args.hard, "target_count": args.count,
                "accepted_count": len(accepted), "success": len(accepted) >= args.count,
                "accepted": accepted, "attempts": attempts,
            }, indent=2) + "\n")
    finally:
        session.close()

    summary = {
        "task": TASK_NAME,
        "hard": args.hard,
        "target_count": args.count,
        "accepted_count": len(accepted),
        "success": len(accepted) >= args.count,
        "accepted": accepted,
        "attempts": attempts,
    }
    (out / "batch_result.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[ICL051 BATCH DONE] accepted={len(accepted)}/{args.count} success={summary['success']}", flush=True)
    sys.exit(0 if summary["success"] else 1)


if __name__ == "__main__":
    main()
