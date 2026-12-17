"""Write the labeled brent goose segments: 20 records each, one label each.

Input, as released (`docs/descriptions.md`, Brent goose data):

- ACC: one Ornitela CSV per filmed goose, raw counts, UTC.
- Annotations: one .xlsx per video, one row per START or STOP of a behaviour,
  in seconds from the video start. Two sets: the clean files Jan used, and his
  first version, "With transition moments (not used)".

Steps:

1. Each tag is calibrated with one scale, from its still records
   (`behavior/data.py::acc_calibrate`, scale_only). x and y are swapped to the
   UvA-BiTS axes (`docs/methods.md`, Ornitela data).
2. Video time to UTC: the video start is in the observation id, in CEST, and
   UTC is video time - 2 h + 1 s (`shift_s`). The observation id is used, not
   the file name: two file names have a typo in the time or the year.
3. Each bout is cut into segments of 20 records from its first record, inside
   one run of records at most `max_gap_s` apart.
4. Each segment gets the speed of the GPS fix nearest its first record, in
   m/s, and the time to that fix, `gps_gap_s`. While the tags recorded
   continuously, they fixed GPS once every 300 s, so the gap can be minutes;
   `exps/eval_goose_heads.py` chooses what to do with it.

Writes one row per record: set, bird, device_id, video_start_cest (the video
start, Dutch summer time), video_s (seconds from the video start to the
segment's first record), label, segment, time_utc, x, y, z (g), speed (m/s),
gps_gap_s. So time_utc of a segment's first record = video_start_cest - 2 h +
1 s + video_s.

  /home/fatemeh/miniconda3/envs/bird/bin/python scripts/data/prepare_brent_goose_data.py
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from behavior import data as bd


def read_tag(csv_file):
    """Calibrated ACC records of one tag, x and y swapped, and its GPS fixes."""
    d = pd.read_csv(csv_file)
    d["time"] = pd.to_datetime(d.UTC_timestamp, format="mixed")  # UTC
    gps = d[(d.datatype == "GPS") & (d.Latitude != 0)]
    gps = gps.assign(speed=gps["speed_km/h"] / 3.6)[["time", "speed"]]
    acc = d[d.datatype.str.startswith("SEN_ACC")].sort_values("time")
    res = bd.acc_calibrate(acc.acc_x, acc.acc_y, acc.acc_z, fs=20, method="scale_only")
    scale = res["params"]["sx"]
    gap = gps.time.diff().median().total_seconds()
    print(
        f"{csv_file.name}: {len(acc)} records, 1 g = {scale:.1f} counts, GPS every {gap:.0f} s"
    )
    acc = pd.DataFrame(
        {
            "device_id": acc.device_id,
            "time_utc": acc.time,
            "x": acc.acc_y / scale,
            "y": acc.acc_x / scale,
            "z": acc.acc_z / scale,
        }
    )
    return acc.reset_index(drop=True), gps.reset_index(drop=True)


def read_bouts(xlsx):
    """One row per bout: video start (CEST), label, start and stop in seconds."""
    x = pd.read_excel(xlsx)
    if (x["Media duration (s)"] == 1000 * x["Observation duration"]).all():
        # Two hand-typed wY0 FLYING files, times in error: one flight, 0 to the end
        x["Time"] = np.where(
            x["Behavior type"] == "START", 0, x["Observation duration"]
        )
    x["k"] = x.groupby(["Observation id", "Behavior", "Behavior type"]).cumcount()
    b = x.pivot_table(
        index=["Observation id", "Behavior", "k"],
        columns="Behavior type",
        values="Time",
    ).reset_index()
    # "15-10-2025 13.26.19.68 wUP ..." is 2025-10-15 13:26:19.68
    p = b["Observation id"].str.extract(r"(\d+)-(\d+)-(\d+) (\d+)\.(\d+)\.(\d+\.\d+)")
    text = p[2] + "-" + p[1] + "-" + p[0] + " " + p[3] + ":" + p[4] + ":" + p[5]
    b["video_start"] = pd.to_datetime(text, format="%Y-%m-%d %H:%M:%S.%f")
    return b.rename(columns={"Behavior": "label", "START": "start", "STOP": "stop"})


def cut_segments(acc, start, stop, glen, max_gap_s):
    """Index lists of `glen` records in [start, stop), each inside one run."""
    t = acc.time_utc.values
    i, j = np.searchsorted(t, np.datetime64(start)), np.searchsorted(
        t, np.datetime64(stop)
    )
    gaps = np.diff(t[i:j]) / np.timedelta64(1, "s") > max_gap_s
    runs = np.split(np.arange(i, j), np.flatnonzero(gaps) + 1)
    return [r[k : k + glen] for r in runs for k in range(0, len(r) - glen + 1, glen)]


def main(cfg):
    out_file = Path(cfg.out_file)
    if out_file.exists():
        raise FileExistsError(f"{out_file} exists; give a new name")
    root = Path(cfg.data_path)
    sets = {
        "clean": sorted((root / "Annotations").glob("*.xlsx")),
        "transition": sorted(
            (root / "Annotations" / cfg.transition_dir).glob("*.xlsx")
        ),
    }
    tags = {bird: read_tag(root / f) for bird, f in cfg.tags.items()}
    parts, n = [], 0
    for set_name, files in sets.items():
        for xlsx in files:
            bird = re.search(r"w(TT|UP|Y0)", xlsx.name).group(0)
            acc, gps = tags[bird]
            for b in read_bouts(xlsx).itertuples():
                t0 = b.video_start + pd.Timedelta(seconds=cfg.shift_s)
                start, stop = t0 + pd.Timedelta(seconds=b.start), t0 + pd.Timedelta(
                    seconds=b.stop
                )
                for idx in cut_segments(acc, start, stop, cfg.glen, cfg.max_gap_s):
                    seg = acc.iloc[idx].copy()
                    first = seg.time_utc.iloc[0]
                    fix = (gps.time - first).abs().idxmin()
                    seg = seg.assign(
                        set=set_name,
                        bird=bird,
                        video_start_cest=f"{b.video_start}",
                        video_s=round((first - t0).total_seconds(), 2),
                        label=b.label,
                        segment=n,
                        speed=gps.speed[fix],
                        gps_gap_s=abs((gps.time[fix] - first).total_seconds()),
                    )
                    parts.append(seg)
                    n += 1
    cols = ["set", "bird", "device_id", "video_start_cest", "video_s", "label"]
    cols += ["segment", "time_utc"]
    df = pd.concat(parts)[cols + ["x", "y", "z", "speed", "gps_gap_s"]]
    out_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_file, index=False, float_format="%.6f")
    print(f"\n{n} segments of {cfg.glen} records in {out_file}")
    counts = (
        df.groupby(["label", "set", "bird"]).segment.nunique().unstack(["set", "bird"])
    )
    print(counts.fillna(0).astype(int).to_string())


if __name__ == "__main__":
    config = {
        "data_path": "/home/fatemeh/Downloads/bird/data/brent_goose",
        "transition_dir": "With transition moments (not used)",
        # bird: its tag file (Jan's email of 2026-12-03, ACC_correct/match_tag_bird.txt)
        "tags": {
            "wTT": "ACC_correct/240932_20241018_000000.csv",
            "wUP": "ACC_correct/370393_20251016_000000.csv",
            "wY0": "ACC_correct/370389_20251016_000000.csv",
        },
        "shift_s": -7199,  # UTC = video time (CEST) - 2 h + 1 s
        "glen": 20,  # records per segment, 1 s at 20 Hz
        # Records are 50 ms apart; the clock sometimes adds 10 ms. A missing
        # record shows as 100 ms or more, and ends a run.
        "max_gap_s": 0.06,
        "out_file": "/home/fatemeh/Downloads/bird/data/brent_goose_final/brent_goose_segments_v2.csv",
    }
    main(OmegaConf.create(config))
