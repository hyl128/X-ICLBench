# ICL049_align_blocks

## Dual X5

The right arm pushes a 25 cm wood-colored ruler with both fingers open.
The ruler aligns three red 35 mm cubes. The left arm stays parked. Clean and
Hard use the same `AlignBlocks` class and the registered RoboDojo
`align_blocks` environment.

### Run a single episode

Follow the [repository setup](../../../docs/installation.md). Fetch the task
and shared Git LFS assets. Both robots reuse the ruler and cube USDs under
`assets/shared/objects`. The X5 worker links them into a temporary asset tree
alongside the official robot, camera stand and scene. The ruler's length is
baked into the mesh, with unit scale at runtime.

Run from the repository root with an available GPU and fresh output directories.

```bash
python scripts/collect.py --robot x5 --task ICL049 --check
python scripts/collect.py --robot x5 --task ICL049 --split clean --gpu 0 \
    --start-episode 0 --seed 49000 --attempts 1 --output outputs/ICL049/clean
python scripts/collect.py --robot x5 --task ICL049 --split hard --gpu 0 \
    --start-episode 0 --seed 149000 --batch-seed 491117 --attempts 1 \
    --output outputs/ICL049/hard
```

### Layout selection and replay

- `assets/x5_pushes.json` contains the ruler and cube poses for 75 layouts
  derived from human demonstrations. The worker applies the selected poses
  to `assets/x5_layout.json` and verifies the resulting SHA-256 digest.
  Both splits use the same layout for a given slot.
- Hard restores 12 distractors and a tabletop style per slot from
  `assets/x5_hard_layouts.json`. Lighting follows the shared batch schedule.
  The expert checks the ruler sweep, the arm links, the rendered object masks
  and tabletop contact. The historical 12% visible coverage target is advisory.
  Each distractor needs at least 40 visible pixels. Clutter must occupy at
  least six grid cells.
- Use `--start-episode` and `--episodes` to select slots 0 through 74. The
  launcher adds the slot index and 100003 per retry to the base seed. The
  selected poses stay fixed through retries. For historical input replay,
  choose one slot, set `--attempts 1` and subtract its index from
  `clean_source_seed` for Clean or `source_seed` for Hard. Keep the Hard
  batch seed at 491117. For example, Clean slot 55 used worker seed 49056,
  so its base seed is 49001.
- Append `-- --layout-file /path/to/layout.json` to check a recorded layout
  against the selected slot. The worker runs planning and physics again.

### Motion and acceptance

`x5/task.py` measures the fingertip height using the X5 collision meshes.
`x5/motion.py` permits planned contact with the ruler during approach,
pushing and retreat. It retains the cube obstacles. Native cuRobo checks
the proposed approach and every 4 mm push segment before execution.
PhysX contact reports must show finger contact with the ruler and ruler
contact with each cube. Any direct robot-to-cube contact rejects the episode.

`x5/validation.py` checks the recorded trajectory independently of the
live reward. Initial line error must be at least 10 mm. The ruler must move
over 80 mm and each cube over 25 mm. Cube lift must stay below 7 mm. Final
line error must be under 8 mm and each cube axis within 8 degrees of the
line. The arms must return home with open grippers. Four checks spaced
0.5 s apart must pass, with at most 1 mm of position variation over the
last two seconds.

The [shared X5 collector](../../core/common/x5_collection/) writes five
RGB videos, depth, camera poses, joint states, actions, end-effector poses
and deltas, object trajectories, layout and seed metadata, and validation
reports. The seven configuration files in `configs/` define the task,
motion and acceptance settings.

### X5 regression

All 75 Clean and 75 Hard historical object trajectories and contact summaries
passed the offline alignment checks. Only slot 000 was run afresh for each
split. Each fresh run matched all 47 motion phases and their physics steps,
all 670 frame indices per camera and the original layout. All 3,350 depth
buffers per run were checked for length and nonzero data.

| Split | Ruler travel | Smallest cube displacement | Final line error | Direct robot-to-cube contacts |
| --- | ---: | ---: | ---: | ---: |
| Clean | 170.714 mm | 66.564 mm | 0.00069 mm | 0 |
| Hard | 170.715 mm | 66.555 mm | 0.00100 mm | 0 |

Clean matched the reference joint, action, pose and delta fields exactly.
Hard reproduced the table, lighting and 12 clutter poses. Its largest
absolute difference across those four streams was 4.92e-5. The third cube
received 8,010 ruler contact reports versus 8,012 in the reference. Both
runs passed the live reward, contact and stability checks.

## Franka

Clean and Hard case 000 use the controller in
`collection_tools/franka/variants/local_clean/run_franka.py`.
Their separate frozen plans are registered in `configs/franka_collection.json`.
The Hard scene restores its original table appearance, lighting and distractors.

```bash
python scripts/collect.py --robot franka --task ICL049 --split clean --gpu 0
python scripts/collect.py --robot franka --task ICL049 --split hard --gpu 0
```

Hard case 000 passed a fresh rollout with 290 synchronized frames, seven
Parquet streams and five fully decoded videos. The source inventory records
the archived controller provenance. Each split has one tested sample.
