# Reuse Audit

## Required artifacts

- Gaussian checkpoint: `${MODEL_DIR}/chkpnt30000.pth`
- Gaussian SHA-256: `0d36322111b437f4c0802e6d49505fda2626c841dac37cdb5189633cbfadc20f`
- Deformation checkpoint: `${MODEL_DIR}/deform/iteration_30000/deform.pth`
- Deformation SHA-256: `d774bb6ef76719e123237d76b3abd94face4e05e05ab13edb2298ed45be6c66e`
- Baseline reference: `${MODEL_DIR}/eval_gsrf_metrics/gsrf_style_summary.json`
- Dataset workdir: a WRF-style copy of the exact nested-FPS N=50 split.

The data workdir contains `train_index.txt`, `test_index.txt`, `tx_pos.csv`,
`gateway_info.yml`, `points3D.ply`, and `spectrum/*.png` under `data_test200/`.

## Dataset and split hashes

```json
{
  "train_index_sha256": "c4bdc9b5463bbef1ace783c2f7b4f04149c9f3ec8ad752246bc5812a6ea7ac85",
  "test_index_sha256": "e0c80e9886dad323d4ba392f76fd14b15e3ad0e1828fc1c60db33a23ab6cdc54",
  "tx_positions_sha256": "c7f560952555ae95b05ba3663d0212baaa8c62e80073be32d67098f2e943f885",
  "gateway_sha256": "e04ec8dba6f4828898c6f4245cfb55283c75e94d46bac33d07382ee5c1dd182a",
  "point_cloud_sha256": "6e0c45d02fa7f57b3c506ba43cf23c2bfe4b86159da82545cefcdba5c5d2a1cf",
  "spectra_filehash_manifest_sha256": "5f8546995dda6fa917477ef9e7b77152df506eb987c9cc33a81a42470840bda8"
}
```

The split contains 50 training Tx positions and the fixed official 1,225-Tx
test set, drawn from 6,123 total Tx positions. PNG spectra are divided by 255
to `[0,1]`; Tx coordinates are read directly from `tx_pos.csv` without extra
normalization.

The fixed receiver renderer origin is
`[-0.26165691018104553, 4.9931488037109375, -0.25999999046325684]` in Gaussian
world coordinates. The original public N=50 result did not retain the
deformation weights, so this audit uses an exact same-split retraining that
saves the paired Gaussian and MLP states.
