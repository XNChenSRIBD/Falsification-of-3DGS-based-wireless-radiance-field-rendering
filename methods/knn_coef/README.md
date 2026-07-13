# kNN-coef implementations

- `dof_stage0_tier0_nerf2_rfid/`: complete NeRF2 Stage-0/Tier-0 code used to
  load the spectrum matrix, fit SVD bases, and run later kNN-coef rounds.
- `rfid_sample_scale_experiments/.../make_knn_gsrf_wrf_cross_eval.py`: exact
  NeRF2 N=50/200 cross-method evaluation wrapper.
- `eval_knn_coef_c1.py`: portable evaluator for the committed Sionna PNG dataset.
- `run_knn_coef_grid_benchmark.py`: grid search used with the original Sionna
  NumPy generation output.

The NeRF2 wrapper preserves original experiment paths for auditability. Set its
root constants to your extracted dataset/work directory, or import the functions
from `dof_stage0_tier0_nerf2_rfid/src` in a new driver.

