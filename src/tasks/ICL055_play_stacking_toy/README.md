# ICL055_play_stacking_toy

Place each colored geometric piece onto its matching Montessori pillar until the stacking toy is complete.

This package contains the X5 task source, human-first-frame aligned layouts, task-local assets, and a portable collection entry supporting `clean` and `hard` splits through the repository launcher.

```bash
python scripts/collect.py --task ICL055_play_stacking_toy --split clean --gpu 0 --seed 55000 --episodes 1 --output outputs/ICL055_play_stacking_toy/clean
python scripts/collect.py --task ICL055_play_stacking_toy --split hard --gpu 0 --seed 55000 --batch-seed 55000 --episodes 1 --output outputs/ICL055_play_stacking_toy/hard
```

The native task implementation and shared helpers live under `native/`. Collected demonstrations, caches, and machine-specific cluster wrappers are excluded.
