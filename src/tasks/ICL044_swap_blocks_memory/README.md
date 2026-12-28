# ICL044_swap_blocks_memory

Observe both colored blocks, exchange their locations via a temporary staging spot, and preserve their original orientations.

This package contains the X5 task source, human-first-frame aligned layouts, task-local assets, and a portable collection entry supporting `clean` and `hard` splits through the repository launcher.

```bash
python scripts/collect.py --task ICL044_swap_blocks_memory --split clean --gpu 0 --seed 44000 --episodes 1 --output outputs/ICL044_swap_blocks_memory/clean
python scripts/collect.py --task ICL044_swap_blocks_memory --split hard --gpu 0 --seed 44000 --batch-seed 44000 --episodes 1 --output outputs/ICL044_swap_blocks_memory/hard
```

The native task implementation and shared helpers live under `native/`. Collected demonstrations, caches, and machine-specific cluster wrappers are excluded.
