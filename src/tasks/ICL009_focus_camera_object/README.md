# ICL009 native X5 reference replay

The Clean and Hard reference layouts come from the ICL009 v188 native X5 runs for seed `20261252`, layout index `1`. Both source runs passed independent task validation and five-view RGB/depth alignment. The layouts are under `assets/reference_layouts`. The corresponding metadata, calibrated camera overlay and collision inputs are in the verified `icl009-repro-v188.tar.gz` resource bundle. The bundle contains no recorded episodes.

The team copy of the bundle is at `/nas/yujunhan/ICL009_repro_v188_20261225/icl009-repro-v188.tar.gz`. Ask the dataset owner for access if needed. `assets/repro-manifest.json` records the source runs and expected hashes. The camera overlay includes the original RoboDojo `camera/00002` model and relative textures, the calibrated v50b camera wrapper, and the target pool. Keep the bundle in the team asset store pending redistribution approval for the original camera and texture files.

## Prepare the replay environment

Run from the repository root. Point `ROBODOJO_ROOT` and `ROBODOJO_ASSET_ROOT` at the official checkout and full asset library, and set `ROBODOJO_ISAACLAB_ROOT`, `ROBODOJO_UTILS_SHIM`, and `ROBODOJO_CLUTTER_CATALOG` as in the installation guide. Use a fresh path for the generated overlay.

```bash
task=src/tasks/ICL009_focus_camera_object
bundle=/nas/yujunhan/ICL009_repro_v188_20261225/icl009-repro-v188.tar.gz

python "$task/collection_tools/prepare_repro.py" "$bundle" --check
python "$task/collection_tools/prepare_repro.py" "$bundle" \
  --output "$PWD/outputs/icl009-reference" \
  --robodojo-root "$ROBODOJO_ROOT" \
  --official-assets "$ROBODOJO_ASSET_ROOT" \
  --clutter-catalog "$ROBODOJO_CLUTTER_CATALOG"

source "$PWD/outputs/icl009-reference/runtime.env"
export PYTHONPATH="$PWD/src:$PWD/$task/collection_tools:$ROBODOJO_ROOT:$ROBODOJO_UTILS_SHIM${PYTHONPATH:+:$PYTHONPATH}"
```

## Run one episode per split

Use the RoboDojo Isaac Sim interpreter for the native replay.

```bash
for split in clean hard; do
  "$ISAAC_PYTHON" -m icl009_runtime.run_episode \
    --robodojo-root "$ROBODOJO_ROOT" --render-gpu 0 --isolate-gpu \
    --seed 20261252 --split "$split" --hard-batch-seed 43 --layout-index 1 \
    --layout "$ICL009_REFERENCE_ROOT/$split/layout.json" \
    --layout-metadata "$ICL009_REFERENCE_ROOT/$split/layout.meta.json" \
    --output-dir "$PWD/outputs/icl009-replay-$split"
done
```

Inspect `result.json` for the task verdict and verify all five RGB files, `video_frames.jsonl`, and `depth.parquet` for frame alignment. The original runs are reference evidence. A successful resource check confirms the inputs for a replay but does not perform a new Isaac Sim acceptance run. This task uses the native expert entry point documented in `docs/native-experts.md`.
