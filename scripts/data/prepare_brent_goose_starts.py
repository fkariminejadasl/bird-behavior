"""The brent goose training file, in the format of `starts.csv`.

Reads the segments of `scripts/data/prepare_brent_goose_data.py` and keeps one
label set, the transition labels (`docs/descriptions.md`, Brent goose data).
Writes one row per record, no header, as `starts.csv`: device_id, datetime,
index, label, x, y, z (g), speed (m/s). So `behavior/data.py::load_csv_pandas`
reads it, with rules 7-9 of `docs/methods.md`.

- datetime: the video start in UTC, in whole seconds. It takes the place of the
  GPS fix of the gull and spoonbill files, so a split by fix keeps each video
  whole, on one side.
- index: the record's place from the video start, 20 per second.
- label: the code of `GOOSE_NAMES`.

  /home/fatemeh/miniconda3/envs/bird/bin/python scripts/data/prepare_brent_goose_starts.py
"""

from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

# The labels of the transition set, codes in alphabetical order
GOOSE_NAMES = {
    0: "Alert",
    1: "Antagonistic behaviour",
    2: "Drinking",
    3: "Flying",
    4: "Foraging (sitting)",
    5: "Foraging (standing/walking)",
    6: "Grooming",
    7: "Resting",
    8: "Swimming",
    9: "Walking",
}


def main(cfg):
    out_file = Path(cfg.out_file)
    if out_file.exists():
        raise FileExistsError(f"{out_file} exists; give a new name")
    df = pd.read_csv(cfg.segments_file)
    df = df[df.set == cfg.label_set].sort_values(["segment", "time_utc"])
    codes = {name: code for code, name in GOOSE_NAMES.items()}
    assert set(df.label) == set(codes), set(df.label) ^ set(codes)
    video_utc = pd.to_datetime(df.video_start_cest, format="ISO8601") - pd.Timedelta(
        hours=2
    )
    rows = pd.DataFrame(
        {
            "device_id": df.device_id,
            "datetime": video_utc.dt.floor("s").dt.strftime("%Y-%m-%d %H:%M:%S"),
            "index": (df.video_s * 20).round().astype(int)
            + df.groupby("segment").cumcount(),
            "label": df.label.map(codes),
            "x": df.x,
            "y": df.y,
            "z": df.z,
            "speed": df.speed,
        }
    )
    rows.to_csv(out_file, header=False, index=False, float_format="%.6f")
    n = df.segment.nunique()
    print(f"{n} segments, {df.video_start_cest.nunique()} videos, in {out_file}")
    print(df.groupby("segment").label.first().value_counts().to_string())


if __name__ == "__main__":
    config = {
        "segments_file": "/home/fatemeh/Downloads/bird/data/brent_goose_final/brent_goose_segments_v2.csv",
        "label_set": "transition",
        "out_file": "/home/fatemeh/Downloads/bird/data/brent_goose_final/brent_goose_starts.csv",
    }
    main(OmegaConf.create(config))
