"""Use saved samples as a SMALL validation population, never as full TLC data."""
import argparse
import contextlib
import io
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/group_a/full"))
from clean_month import clean_month


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--samples", type=Path, required=True)
parser.add_argument("--root", type=Path, required=True)
args = parser.parse_args()
if args.root.exists():
    raise FileExistsError("Use a new validation directory")
files = sorted(args.samples.glob("model_sample_*.parquet"))
if len(files) != 48:
    raise ValueError("Expected 48 saved sample files")
parts = []
for path in files:
    frame = pd.read_parquet(path, columns=["PULocationID", "pickup_borough_raw"])
    parts.append(frame.drop_duplicates())
zones = pd.concat(parts).drop_duplicates()
if zones["PULocationID"].duplicated().any():
    raise ValueError("Inconsistent zone mappings in validation samples")
zones = zones.rename(columns={"PULocationID": "LocationID", "pickup_borough_raw": "Borough"})
zones["Zone"] = "validation lookup"
zones["service_zone"] = "validation lookup"
args.root.mkdir(parents=True)
zones.to_csv(args.root / "validation_zones.csv", index=False)
(args.root / "VALIDATION_ONLY.txt").write_text(
    "This directory uses 0.5% shared samples as a validation population. "
    "It is NOT the full TLC dataset.\n"
)
for source in files:
    name = source.stem.removeprefix("model_sample_")
    year, month = map(int, name.split("-"))
    options = argparse.Namespace(
        input=source, zone_lookup=args.root / "validation_zones.csv",
        year=year, month=month, sample_fraction=1., seed=None,
        batch_size=17003, force=False,
        sample_output=args.root / "clean" / f"model_full_{name}.parquet",
        summary_output=args.root / "summaries" / f"monthly_summary_{name}.csv",
        audit_output=args.root / "audits" / f"cleaning_audit_{name}.json",
    )
    with contextlib.redirect_stdout(io.StringIO()):
        result = clean_month(options)
    if not (result["status"] == "PASS" and result["counts"]["sample_rows"] ==
            result["counts"]["shared_valid_rows"] == result["input_metadata_rows"]):
        raise ValueError("Validation cleaning changed the already-clean sample")
    print(name, result["counts"]["sample_rows"], flush=True)
