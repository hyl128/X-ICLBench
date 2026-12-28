# ICL050_arrange_largest_number

## Dual X5

The X5 expert uses RoboDojo's registered `arrange_largest_number` environment,
the native cuRobo planner and physical gripper contact. It places 8, 7, 2 and 0 on
the four pads in descending order. The left arm handles 8 and 7, the right arm 2 and 0.

Use the [repository setup](../../../docs/installation.md) and fetch Git LFS assets.
Run these commands from the repository root with an available GPU and a fresh
output directory for each run.

```bash
python scripts/collect.py --task ICL050 --robot x5 --check
python scripts/collect.py --task ICL050 --robot x5 --split clean --gpu 0 \
    --seed 5001 --episodes 1 --output outputs/ICL050/clean
python scripts/collect.py --task ICL050 --robot x5 --split hard --gpu 0 \
    --start-episode 0 --seed 3150000 --batch-seed 501117 --episodes 1 \
    --output outputs/ICL050/hard
```

- **Clean** samples digit positions and yaw from the worker seed. The source
  layout fixes the room, pads, camera stand and task assets. Each candidate
  grasp must pass cuRobo preflight and a measured lift of at least 35 mm.
- **Hard** uses the episode slot (0–74) to pick one of 75 previously accepted
  pairings in `assets/x5_hard_layouts.json`. Each slot stores a Clean layout
  seed, a table style and 12 catalog objects with their placements. Slots 0–49
  use train assets and 50–74 allow evaluation assets. The batch seed controls
  the shared lighting schedule. The worker seed controls the simulation and
  texture variation. Retry attempts retain the slot. Each run checks rendered
  masks, tabletop support, obstacle clearance and actual full-arm motion. The
  historical 12% visible coverage target is advisory. Every object must have
  at least 40 visible pixels, with clutter distributed over at least six cells.
- **Replay** uses the saved worker seed, split, slot and batch seed. Append
  `-- --layout-file /path/to/layout.json` to reuse an exact layout. Hard rejects
  a layout that differs from its slot to keep the digit and clutter poses paired.
  The launcher increments the seed by the slot and by 100003 per retry.
  An explicit layout re-runs motion planning and physics.

Both splits use `x5/task.py` and the same movement sequence. The
[shared X5 code](../../core/common/x5_collection/) handles recording, clutter and
clearance checks. The [glyph expert](../../core/common/glyphs/) handles
phase-specific contact limits for 050 and 061.
The seven task configs contain the numeric settings. `configs/modules.json`
selects the default repository modules. The two arms must return home with
open grippers and pass the official reward and four consecutive stability checks.

`result.json` reports the validation results. Each accepted episode includes
the seed and layout, five RGB videos, frame-to-step indices, object trajectories
and six Parquet streams. The X5 writer keeps the historical link6 world pose
(xyz and wxyz) and six-dimensional Cartesian delta (xyz and rotation vector).
The first delta is zero. Clean records the first step at or after each 30 Hz
timestamp. Hard rounds to the nearest physics step.

### X5 regression

One fresh episode per split was run with the seeds above. Both passed native
reward, measured placement and recording checks. Each produced 2,115 frames
per camera and 10,575 depth rows. All 52 motion events and all frame-to-step
indices matched the corresponding reference in each split.

| Split | Largest final XY error | Largest absolute difference across joint, EE pose, EE delta and action fields |
| --- | ---: | ---: |
| Clean | 6.53 mm | 0 |
| Hard | 10.39 mm | 4.90e-5 or less |

The placement limit is 18 mm. Hard slot 0 reproduced all 12 clutter placements,
the tabletop and lighting. Visible coverage was 13.72%. All 75 saved layout
pairs were checked offline. Only slot 0 was physically tested in Hard mode.

## Franka

Clean and Hard case 000 use the controller in
`collection_tools/franka/variants/local_clean/run_franka.py`.
Their separate frozen plans are registered in `configs/franka_collection.json`.

```bash
python scripts/collect.py --robot franka --task ICL050 --split clean --gpu 0
python scripts/collect.py --robot franka --task ICL050 --split hard --gpu 0
```

Hard case 000 uses the demonstrated grasp profile 1. Its headphones wrapper
retains the original geometry and scale and translates the model to match its
bottom-centered catalog frame. The plan preserves the original asset hash
and placement metadata alongside the corrected bounds.

Hard case 000 passed a fresh rollout with 817 synchronized frames, seven
Parquet streams and five fully decoded videos. Each split has one tested sample.
