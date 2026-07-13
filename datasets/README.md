# Dataset card

## NeRF2 RFID spatial spectra

- File: `nerf2/s23-dataset.tar.gz`
- Size: 55,118,660 bytes
- SHA-256: `2edaa3807e05206dc91e3ae69e7528c441fd66f45cfd8894fb9ff47cfcb9cb53`
- Samples: 6123 Tx positions
- Label resolution: `360 x 90`
- Included split: official train/test index files
- Source lineage: public NeRF2 RFID data distributed with the GSRF experiment

The archive is intentionally kept unchanged so that file IDs and official
splits remain byte-for-byte reproducible. Users are responsible for checking
the original dataset terms before redistributing derived copies.

## Sionna Munich C1 fixed-Rx / moving-Tx

- Directory: `sionna_c1_tx2000/data/source_common`
- Samples: 2000 Tx positions
- Label resolution: `360 x 90` grayscale PNG
- Receiver: fixed 4x4 half-wavelength planar array
- Propagation: configured LOS/reflection/scattering/refraction; no diffraction
- Split: 200 grid-balanced training Tx and 1800 test Tx
- Coordinate preprocessing: `(xyz - [-134, -206, 1.5]) / 50`
- Spectrum files: 2000
- `tx_pos.csv` SHA-256: `c767029b3a57417de947281a188bb7d3dec768bee227aff6e75edfde08454619`

Generation and region-selection scripts are under
`experiments/sionna_nerf2_pseudospectrum`. The committed manifest records the
exact grid, random seed, coordinate normalization, and fixed split.

