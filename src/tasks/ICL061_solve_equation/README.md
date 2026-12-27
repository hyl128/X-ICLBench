# ICL061_solve_equation

## Dual X5

`x5/task.py` registers the same `SolveEquation` expert for Clean and Hard.
It uses RoboDojo's `solve_equation` environment, native cuRobo planning and
physical finger contact. The solver fills one missing operand, operator or
result digit. It checks the unique arithmetic answer against the environment
before moving either arm.

Follow the [repository setup](../../../docs/installation.md) and fetch the shared
clutter assets with Git LFS. The RoboDojo asset directory must contain the
X5 robot, camera stand, cube cushion, numbers 1 through 9, the four arithmetic
operators and the equals sign. Workers convert packaged objects to USD in a
temporary asset tree. The shared RoboDojo checkout stays unchanged.

Run from the repository root. Use a free GPU and a fresh output directory.

```bash
python scripts/collect.py --robot x5 --task ICL061 --check
# Slot 1, missing number in 2 + ? = 7
python scripts/collect.py --robot x5 --task ICL061 --split clean --gpu 0 \
    --start-episode 1 --seed 61012 --attempts 1 --output outputs/ICL061/clean
# Slot 0, missing operator in 2 ? 7 = 14
python scripts/collect.py --robot x5 --task ICL061 --split hard --gpu 0 \
    --start-episode 0 --seed 2161000 --batch-seed 611117 --attempts 1 \
    --output outputs/ICL061/hard
```

### Layouts and replay

- Both splits index the same 75 human-derived layouts in `assets/x5_equations.json`.
  The bank contains 60 number problems and 15 operator problems. Each object
  entry stores a template index, label, position and quaternion in wxyz order.
  The worker expands the templates and verifies the saved layout digest.
- Clean uses the standard scene. Hard adds the matching tabletop and 12 clutter
  placements from `assets/x5_hard_layouts.json` and the shared lighting schedule.
  Render checks require at least 40 pixels per object and six occupied grid
  cells. The 12% coverage target is advisory. Full-link clearance is checked
  throughout execution.
- Select slots with `--start-episode` and `--episodes`. The launcher adds the
  slot index and 100003 per retry to the base seed. Retries keep the same
  equation. For exact input replay, use the same split, slot and batch seed,
  subtract the slot index from the recorded worker seed and run one attempt.
  Append `-- --layout-file /path/to/layout.json` to check the supplied layout
  against the selected slot. Planning and physics run again.

### Motion and validation

The [shared X5 code](../../core/common/x5_collection/) handles recording and clutter.
The [glyph expert](../../core/common/glyphs/) handles gripper contact. The equation expert tests multiple transfer heights and
an empty-hand escape before closing the fingers. Hard also checks each pose
plan with forward kinematics and budgets execution time using 0.75 rad/s.

The official reward and measured checks must pass five times in a row at
0.5 s intervals. The selected glyph must rise at least 35 mm, land within
18 mm of its pad and remain upright. Other glyphs must stay within 12 mm
of their initial positions. Both grippers must open and both arms return
home. The recorded final window must span at least 2 s with less than 0.5 mm
position excursion, 0.5 degrees of rotation and 5 mm/s pose-derived speed.

Each episode saves five synchronized RGB videos, depth, camera poses, joints,
actions, end-effector poses and six-axis deltas, plus the object trajectory,
layout, seed and validation reports. The white sheet changes only the visual
appearance of the official equation pads. Their colliders and labels remain.

### X5 regression

Each of the 75 reconstructed layouts matched its historical digest and
solution. The two commands above also passed fresh PhysX runs, official
reward checks and post-recording validation.

| Split and slot | Selected glyph | Frames per camera | Depth rows | Final XY error |
| --- | --- | ---: | ---: | ---: |
| Clean 001 | 5 | 481 | 2,405 | 0.162 mm |
| Hard 000 | multiplication | 813 | 4,065 | 0.162 mm |

Clean matched all eight motion events and the first 466 recorded frame indices
and physics steps. The fifth settling check added 15 frames. Hard reproduced
the tabletop, lighting, 12 clutter placements and 13 motion phases. The later
Hard timing guards increased the duration from 589 to 813 frames. Measured
clutter coverage was 12.24% and the minimum link-to-clutter clearance estimate
was 149.7 mm. The other slots were verified offline only.

## Franka

See [the source inventory](../../../docs/franka-sources.md) for the selection policy.

- clean `sim_franka/ICL061_solve_equation/clean/episode_000/source` → `native`.
- hard `sim_franka/ICL061_solve_equation/hard/episode000/source` → `variants/hard`.

The registered Franka Hard sample replays episode 000 with the source texture,
lighting, and distractors. The robot, table geometry, and cameras use the
shared Franka configuration.

```bash
python scripts/collect.py --robot franka --task ICL061 --split hard --gpu 0
```
