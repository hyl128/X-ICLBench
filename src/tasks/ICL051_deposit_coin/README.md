# ICL051_deposit_coin

Pick the coin from the vertical coin holder, align it with the narrow top slot, and insert it into the piggy bank.

This package contains the X5 task source, human-first-frame aligned layouts, task-local assets, and a portable collection entry supporting `clean` and `hard` splits through the repository launcher.

```bash
python scripts/collect.py --task ICL051_deposit_coin --split clean --gpu 0 --seed 51000 --episodes 1 --output outputs/ICL051_deposit_coin/clean
python scripts/collect.py --task ICL051_deposit_coin --split hard --gpu 0 --seed 51000 --batch-seed 51000 --episodes 1 --output outputs/ICL051_deposit_coin/hard
```

The native task implementation and shared helpers live under `native/`. Collected demonstrations, caches, and machine-specific cluster wrappers are excluded.
