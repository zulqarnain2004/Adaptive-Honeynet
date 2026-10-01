"""
Adaptive Deception Mesh — CIC-IDS2018 loader & consolidator
Phase 2, Step 2.
"""

import gc
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

CIC_FILES = {
    "Bruteforce-Wednesday-14-02-2018_TrafficForML_CICFlowMeter.parquet": "Bruteforce",
    "DoS1-Thursday-15-02-2018_TrafficForML_CICFlowMeter.parquet": "DoS",
    "DoS2-Friday-16-02-2018_TrafficForML_CICFlowMeter.parquet": "DoS",
    "DDoS1-Tuesday-20-02-2018_TrafficForML_CICFlowMeter.parquet": "DDoS",
    "DDoS2-Wednesday-21-02-2018_TrafficForML_CICFlowMeter.parquet": "DDoS",
    "Web1-Thursday-22-02-2018_TrafficForML_CICFlowMeter.parquet": "Web Attack",
    "Web2-Friday-23-02-2018_TrafficForML_CICFlowMeter.parquet": "Web Attack",
    "Infil1-Wednesday-28-02-2018_TrafficForML_CICFlowMeter.parquet": "Infiltration",
    "Infil2-Thursday-01-03-2018_TrafficForML_CICFlowMeter.parquet": "Infiltration",
    "Botnet-Friday-02-03-2018_TrafficForML_CICFlowMeter.parquet": "Botnet",
}


def build_processed_dataset() -> Path:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "cic_ids2018_clean.parquet"

    writer = None
    total_rows = 0
    total_dupes_dropped = 0

    try:
        for fname, scenario in CIC_FILES.items():
            path = RAW_DIR / fname
            df = pd.read_parquet(path)

            before = df.shape[0]
            df = df.drop_duplicates()
            total_dupes_dropped += before - df.shape[0]

            df["label_binary"] = (df["Label"] != "Benign").astype("int8")
            df["attack_scenario"] = scenario
            df["source_day"] = fname.split("_TrafficForML")[0]

            for col in df.columns:
                if col in ("Label", "attack_scenario", "source_day", "label_binary"):
                    continue
                df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

            table = pa.Table.from_pandas(df, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(out_path, table.schema)
            writer.write_table(table)

            total_rows += df.shape[0]
            print(f"  wrote {fname}: {df.shape[0]:,} rows (scenario: {scenario})")

            del df, table
            gc.collect()
    finally:
        if writer is not None:
            writer.close()

    print(f"\nCIC-IDS2018 consolidated: {total_rows:,} rows written to {out_path}")
    print(f"Duplicate rows dropped (per-file): {total_dupes_dropped:,}")
    return out_path


if __name__ == "__main__":
    build_processed_dataset()
