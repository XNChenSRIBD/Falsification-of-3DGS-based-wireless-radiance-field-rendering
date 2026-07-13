from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, default=Path("outputs/candidate_regions/candidate_regions_summary.json"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/candidate_regions/probes"))
    parser.add_argument("--python", type=str, default=sys.executable)
    args = parser.parse_args()

    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    args.output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for cand in summary["candidates"]:
        cid = int(cand["candidate_id"])
        rx = cand["suggested_rx_xyz"]
        tx = cand["tx_probe_xyz"]
        center = cand["tx_window_center_xyz"]
        out_dir = args.output_root / f"candidate_{cid:02d}"
        cmd = [
            args.python,
            "smoke_pseudospectrum.py",
            "--rx-position",
            str(rx[0]),
            str(rx[1]),
            str(rx[2]),
            "--tx-position",
            str(tx[0]),
            str(tx[1]),
            str(tx[2]),
            "--tx-region-center",
            str(center[0]),
            str(center[1]),
            str(center[2]),
            "--output-dir",
            str(out_dir),
        ]
        print("RUN", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        path_summary = json.loads((out_dir / "path_summary.json").read_text(encoding="utf-8"))
        rows.append(
            {
                "candidate_id": cid,
                "rx_xyz": rx,
                "tx_probe_xyz": tx,
                "num_paths_axis": int(path_summary["cir"]["num_paths_axis"]),
                "los_like_columns": int(path_summary.get("los_like_columns", -1)),
                "nlos_like_columns": int(path_summary.get("nlos_like_columns", -1)),
                "pseudospectrum_peak": path_summary.get("top_peaks", [{}])[0],
                "pseudospectrum_mean": float(path_summary.get("pseudospectrum_mean", float("nan"))),
                "output_dir": str(out_dir),
            }
        )

    out = {"probe_results": rows}
    (args.output_root / "candidate_probe_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
