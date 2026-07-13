# Sionna NeRF2-style Pseudospectrum Smoke Test

This project builds a small Sionna RT smoke test for a NeRF2-style RFID
spatial pseudospectrum dataset.

The important design choice is that the label is not the ray-tracing AoA path
spectrum exported by Sionna. Instead, the receiver is equipped with a 4x4
planar antenna array. Sionna RT provides the complex narrowband received signal
at each receiver antenna, and the script scans a 360 x 90 azimuth/elevation
grid with a phase-matching beamformer to form a pseudospectrum, following the
measurement idea in Section III-A of the WRF-GS+ paper.

Default smoke-test scene:

- Built-in Sionna scene: `munich`
- Fixed receiver: `[45.0, 90.0, 1.5]`
- Receiver array: 4x4, half-wavelength spacing
- Receiver look-at point / future Tx region center: `[8.5, 21.0, 27.0]`
- Prototype Tx region size: about 50 m x 50 m around the above center
- Smoke-test transmitter: `[8.5, 21.0, 27.0]`
- Carrier: 28 GHz
- Path solver: LOS + specular reflection + diffuse reflection + refraction, max depth 3
- Synthetic array enabled so that Sionna computes center paths and applies the
  Rx array response to produce per-antenna complex measurements. Use
  `--physical-array` to trace each array element as an individual receiver.

Run on the server:

```bash
source /home/xnchen/miniconda3/etc/profile.d/conda.sh
conda activate dist_sensing
export CUDA_VISIBLE_DEVICES=0
cd /home/xnchen/projects/sionna_nerf2_pseudospectrum
python smoke_pseudospectrum.py
```

The script also supports overriding the smoke-test positions, e.g.

```bash
python smoke_pseudospectrum.py \
  --tx-position 28.0 42.0 27.0 \
  --tx-region-center 8.5 21.0 27.0 \
  --output-dir outputs/smoke_munich_synth_wide_offset_pair
```

Main outputs:

- `outputs/smoke_munich_one_pair/config.json`
- `outputs/smoke_munich_one_pair/path_summary.json`
- `outputs/smoke_munich_one_pair/array_measurement.npy`
- `outputs/smoke_munich_one_pair/pseudospectrum_phase.npy`
- `outputs/smoke_munich_one_pair/pseudospectrum_heatmap.png`
- `outputs/smoke_munich_one_pair/pseudospectrum_hemisphere.png`
