# Stage 0 Low-Rank Audit + Tier 0 Baseline

This project implements the requested NeRF2/RFID spatial-spectrum Stage 0 and
Tier 0 experiments.

Default remote run:

```bash
cd /home/xnchen/projects/dof_stage0_tier0_nerf2_rfid
bash scripts/run_all.sh
```

Environment variables:

- `DATA_DIR`: dataset root containing `tx_pos.csv` and `spectrum/*.png`.
- `OUT_DIR`: output directory, defaults to `./outputs`.
- `PYTHON_BIN`: Python executable, defaults to the existing `gsrf_py310` env.
- `MAX_STEPS`: Tier 0 training steps per model, defaults to `8000`.

Outputs:

- `outputs/report.md`
- `outputs/dataset_probe.json`
- `outputs/stage0/`
- `outputs/geometry/`
- `outputs/floor/`
- `outputs/tier0/`
