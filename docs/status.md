# Status

Where the project stands. Read this first. The results tables live here only.
The details of each run are in [experiments_log.md](experiments_log.md), the
reasons in [lesson_learned.md](lesson_learned.md), and what each script does in
[descriptions.md](descriptions.md).

## Working models

- **Gulls: exp197.** `BirdModelSmallDilated` with 7 input channels (IMU x, y, z,
  GPS speed, and the magnitude channels `mag`, `dyn_mag` and `jerk_mag`: the
  length of the acceleration, its length after the segment mean is removed, and
  its change from one record to the next; `add_magnitudes`), trained with a
  random 3D rotation of the acceleration, on `starts.csv`. Valid accuracy 94.52%
  of 438 valid segments (`exps/eval_labeled.py`). It stays on the raw labels,
  not `starts_clean.csv`: see "Retraining on the cleaned labels" in
  `lesson_learned.md`.
- exp194, the same model with 4 channels and no rotation, has the highest valid
  accuracy, 96.35%, but falls to 13.05% when the tag is rotated at random
  (`exps/eval_labeled.py`).
- **Spoonbills: none chosen yet.** Best so far is the exp197 recipe without
  rotation, split by fix (exp207, exp210, exp211): 93.27-94.65% of 505 valid
  segments at epoch 4000 (`exps/eval_spoonbill.py`).

## Data overview

Labeled data, in segments of 20 records (1 s). Details per dataset:
`descriptions.md`, Data.

| dataset           | file                          | segments | labels | birds              | tag                   | split, train / valid segments           |
| ----------------- | ----------------------------- | -------- | ------ | ------------------ | --------------------- | --------------------------------------- |
| gull              | `starts.csv`                  | 4,338    | 9      | 19 gulls           | UvA-BiTS, back        | per segment: 3,900 / 438                |
| spoonbill         | `spoonbill_starts.csv`        | 5,080    | 14     | 9 spoonbills       | UvA-BiTS, back        | by fix: 4,575 / 505                     |
| goose, transition | `brent_goose_starts.csv`      | 16,742   | 10     | 3 geese, 31 videos | Ornitela, neck collar | by video: 14,918 / 1,824 (28 / 3)       |
| goose, clean      | `brent_goose_segments_v2.csv` | 2,815    | 8      | 3 geese, 9 videos  | Ornitela, neck collar | not trained on; test only, 217 segments |

- **Tags.** Ornitela x and y are swapped to the UvA-BiTS axes
  (`docs/methods.md`, Ornitela data, rule 4), so the goose data is swapped. The
  spoonbills carry UvA-BiTS tags (Lok et al. 2023), so no swap; for the one
  begging juvenile, 6381, the tag type is not stated in the files we have.
- **Goose scripts, in order:** `scripts/data/prepare_brent_goose_data.py` turns
  Jan's files into `brent_goose_segments_v2.csv` (both label sets);
  `scripts/data/prepare_brent_goose_starts.py` turns its transition labels into
  the training file `brent_goose_starts.csv`; then
  `scripts/train_species_heads.py` and `exps/eval_species_transfer.py`. Details:
  `descriptions.md`, Brent goose data.
- **Goose, two label sets from Jan,** both labeled from video in BORIS, a video
  annotation tool. Clean is a careful part of the same videos, not the same data
  with better labels: only 9 of the 31 videos, and in them only the clear part
  of each behaviour. Segments, transition / clean: Foraging (standing/walking)
  11,353 / 1,636, Resting 1,700 / 293, Walking 1,267 / 308, Grooming 860 / 270,
  Swimming 676 / 92, Sitting 0 / 188, Flying 152 / 24, Alert 225 / 0,
  Antagonistic behaviour 389 / 0, Drinking 93 / 4, Foraging (sitting) 27 / 0
  (`scripts/data/prepare_brent_goose_data.py`). The 9 clean videos were counted
  once; no script prints them.
- **Every goose model so far is trained on the transition labels** (exp222-236).
  The clean labels are used only as a test, in the 3 goose valid videos: 217
  segments, from the 2 of them that have clean labels
  (`exps/eval_species_transfer.py`).
- **Open: the goose coarse groups.** The coarse output has 4 groups for every
  species: fly, water, land inactive, land active. Jan's categories (Active,
  Inactive, Alert, Motion) are different, so some goose labels are placed by us
  (`COARSE` and `COARSE_JAN` of `scripts/train_species_heads.py`).

## How the numbers are measured

Data and split:

- **Gulls.** `starts.csv`: 4,338 segments of 20 records (1 s), 9 classes. Split
  90/10 within each class (`behavior/utils.py::stratified_split`, seed 32984):
  3,900 train and 438 valid segments. exp199-204 are scored on 437: the valid
  segments that `starts.csv` and `starts_clean.csv` share.
- **Spoonbills.** `spoonbill_starts.csv`: 5,080 segments of 20 records, 14
  labels. Split by fix (`split_by` fix): 4,575 train segments from 702 fixes,
  505 valid segments from 79 fixes. The same birds are in train and valid.
- **Checkpoint.** `<exp>_best.pth` is the epoch with the best valid accuracy, so
  it can be a lucky epoch. From exp199 on, runs are compared at epoch 4000,
  `<exp>_4000.pth` (`save_final`).

Measures, all on the valid split:

- **Accuracy, %**: the share of valid segments given the right class.
- **F1 per class, 0-1**: 2TP / (2TP + FP + FN) over the valid segments
  (`behavior/utils.py::per_class_statistics`).
- **Class-balanced F1 per class, 0-1**: the same, after weighting the confusion
  matrix so that every class has the same number of valid segments, 438 / 9,
  about 49 (`per_class_statistics_balanced`). ExFlap, with 4 valid segments, is
  weighted 12x.
- **Pooled F1**: one F1 for all classes together instead of one per class.
  Plain, every valid segment counts once, so it equals accuracy / 100 and adds
  nothing. Class-balanced, every class counts the same, so it equals the mean
  recall over the classes and shows the rare classes. It is the `Combined` row
  of the training CSVs, and `valid_F1` and `valid_F1_bal` of
  `exps/eval_labeled.py`. Checked on exp194-197: for exp197, plain 0.95 against
  94.52%, class-balanced 0.90 against a mean recall of 0.898.
- **Accuracy at another orientation, %**: accuracy on the same 438 labeled valid
  segments with the accelerometer axes changed: x and y swapped, tilted 20-90
  degrees, or a random 3D rotation, mean of 20 (`exps/eval_labeled.py`).

Label-free checks, on the 115,266 segments of device 6004, which has no labels
(`exps/eval_unlabeled.py`). Each counts predictions that contradict something
known without the model:

- **Speed conflict, % of segments**: the class contradicts the GPS speed, by the
  Table S1 rules of `exps/find_label_noise.py`.
- **Place conflict, % of segments**: walking or pecking at sea, floating or on a
  boat inland. Segments within about 2 km of a coast are never counted; 53% of
  the segments can be.
- **Unseen flip, % of pairs** of consecutive segments in one fix: the class
  changes to one never seen next to it in the labeled data (9 of 36 pairs are
  seen at least 3 times, `exps/label_cooccurrence.py`).
- **Rotation flip, %**: the share of 10 random 3D rotations that change a
  segment's class, mean over the segments.
- **Mean confidence, 0-1**: the mean softmax probability of the predicted class.

Spoonbills against the papers (`exps/eval_spoonbill.py`): F1, 0-1, per class
pooled as each paper pools, scored on records the papers' way. Each valid fix is
cut into 1 s windows from its first record, and every record is scored against
its own label: 602 windows, 12,040 records. How the papers score:
`descriptions.md`, How the papers score.

Across species (`exps/eval_cross_species.py`): each model on every segment of
the other species, all 5080 spoonbill segments or all 4338 gull segments. What
counts as right comes from an ecologist's table (`descriptions.md`, Spoonbill to
gull labels); the spoonbill models are scored with it read backwards.

- **% expected**: the share of a class's segments given the class the table
  expects.
- **% expected or alternative**: or the class it gives as the alternative.

Both species in one model (`exps/eval_joint.py`): each species on the valid
split of its own models, 438 gull segments and 505 spoonbill segments. A joint
prediction is right when it is in the set of joint classes the label can be
(`scripts/train_joint.py`). With 23 classes, one per label, that is the label
itself, so the right behaviour of the other species counts as wrong.

Coarse and per-species heads (`exps/eval_species_heads.py`): the same valid
splits.

- **Fine accuracy, %**: the segment's own species' head gives its label.
- **Coarse accuracy, %**: the coarse head gives the label's group (`COARSE` of
  `scripts/train_species_heads.py`). For a single-species model, its fine
  prediction mapped to the group.
- **Token given or dropped**: the species token set, or both channels 0, as for
  an unknown species.

## Results

### Gulls, labeled

438 valid segments, `<exp>_best.pth` (`exps/eval_labeled.py`).

| exp | what changed                                                                            | accuracy % | class-balanced F1, pooled | accuracy %, x/y swapped | accuracy %, random rotation |
| --- | --------------------------------------------------------------------------------------- | ---------- | ------------------------- | ----------------------- | --------------------------- |
| 194 | `BirdModelSmallDilated`, receptive field the whole segment; no augmentation, 4 channels | 96.35      | 0.92                      | 71.46                   | 13.05                       |
| 195 | + random rotation in training                                                           | 92.24      | 0.84                      | 90.41                   | 90.67                       |
| 196 | exp195 rerun, rotation on GPU                                                           | 92.69      | 0.83                      | 93.15                   | 92.03                       |
| 197 | exp196 + `mag`, `dyn_mag`, `jerk_mag`                                                   | 94.52      | 0.90                      | 94.52                   | 93.66                       |

exp194's receptive field covers the whole segment, which raised accuracy over
the older `BirdModel`, most for Pecking; the switch followed a clear wing beat
read as Manouvre (`lesson_learned.md`, the receptive-field lesson). Without
rotation in training (exp194), accuracy drops once the axes change: clearly with
x and y swapped, to near chance with a random rotation. With rotation
(exp195-197) it barely changes. The magnitude channels (exp197) win back part of
the accuracy that rotation lowers.

### Gulls, label-free

Device 6004, 115,266 segments, `<exp>_best.pth` (`exps/eval_unlabeled.py`).
exp195 was not scored.

| exp | mean confidence | speed conflict % | place conflict % | unseen flip % | rotation flip % |
| --- | --------------- | ---------------- | ---------------- | ------------- | --------------- |
| 194 | 0.89            | 1.45             | 1.18             | 6.66          | 82.76           |
| 196 | 0.91            | 0.09             | 1.45             | 4.92          | 5.37            |
| 197 | 0.95            | 0.11             | 1.09             | 4.04          | 1.72            |

Rotation in training cuts speed conflicts and rotation flips; exp197 has the
fewest place conflicts, unseen flips and rotation flips. Mean confidence does
not rank the models (`lesson_learned.md`).

### Gulls, raw against cleaned labels

Three seeds a side (32984, 1234, 5678), the split held at seed 32984, read at
epoch 4000. Accuracy on 437 valid segments (`exps/eval_labeled.py`), the rest on
device 6004 (`exps/eval_unlabeled.py`). Only speed conflict separates the two:
its ranges do not overlap.

| labels                    | exp           | accuracy %          | speed conflict % | place conflict % | unseen flip %    | rotation flip %  |
| ------------------------- | ------------- | ------------------- | ---------------- | ---------------- | ---------------- | ---------------- |
| raw, `starts.csv`         | 199, 201, 202 | 93.82, 94.05, 94.05 | 0.10, 0.15, 0.13 | 1.12, 1.08, 1.00 | 4.09, 3.97, 3.46 | 1.57, 1.62, 1.34 |
| clean, `starts_clean.csv` | 200, 203, 204 | 93.59, 93.36, 94.05 | 0.03, 0.06, 0.04 | 1.03, 1.07, 1.04 | 3.88, 3.86, 3.44 | 1.61, 1.53, 1.36 |

### Gulls, reliance on GPS speed

All 4338 segments of `starts.csv`, the acceleration kept and only the speed
changed (`exps/speed_reliance.py`). b3 is one ExFlap segment at 4.99 m/s (782,
2014-05-26 10:41:11, index 14).

- **b3 P(ExFlap), 0-1**: its ExFlap probability with the speed set to 0, 5, 10,
  15 and 20 m/s.
- **ExFlap mean P, 0-1**: the mean ExFlap probability of the 38 ExFlap segments,
  with the speed set to 0 and to 20 m/s.
- **Changed, %**: segments whose class changes when the speed changes. A segment
  has one speed, that of its fix, on all its 20 records. Shuffled: the speeds
  are swapped between segments at random, so each segment gets the speed of
  another, mean of 5 shuffles. Speed 0: every segment gets speed 0.

| exp | labels | checkpoint | b3 P(ExFlap), 0/5/10/15/20 m/s | ExFlap mean P, 0 vs 20 m/s | changed, shuffled, % of segments | changed, speed 0, % of segments |
| --- | ------ | ---------- | ------------------------------ | -------------------------- | -------------------------------- | ------------------------------- |
| 197 | raw    | best epoch | 0.67 0.60 0.51 0.42 0.34       | 0.79 vs 0.75               | 30.0                             | 13.7                            |
| 199 | raw    | epoch 4000 | 0.79 0.76 0.66 0.55 0.44       | 0.85 vs 0.83               | 29.5                             | 13.2                            |
| 201 | raw    | epoch 4000 | 0.47 0.67 0.66 0.43 0.19       | 0.81 vs 0.75               | 28.0                             | 12.4                            |
| 202 | raw    | epoch 4000 | 0.84 0.66 0.64 0.65 0.65       | 0.86 vs 0.85               | 27.8                             | 12.0                            |
| 200 | clean  | epoch 4000 | 0.45 0.32 0.16 0.08 0.06       | 0.83 vs 0.72               | 31.1                             | 12.9                            |
| 203 | clean  | epoch 4000 | 0.55 0.69 0.54 0.33 0.24       | 0.84 vs 0.77               | 30.6                             | 13.0                            |
| 204 | clean  | epoch 4000 | 0.84 0.80 0.71 0.58 0.52       | 0.87 vs 0.84               | 29.5                             | 11.5                            |

Models on the cleaned labels change a few more segments when the speeds are
shuffled; with the speed set to 0 they do not differ. The ExFlap sweep depends
on the seed as much as on the labels.

### Spoonbills

505 valid segments, epoch 4000, seeds 32984, 1234, 5678
(`exps/eval_spoonbill.py`).

| rotation in training | exp           | accuracy %          |
| -------------------- | ------------- | ------------------- |
| yes                  | 206, 208, 209 | 84.55, 84.55, 83.96 |
| no                   | 207, 210, 211 | 94.26, 93.27, 94.65 |

Without rotation, about 10 points higher at every seed.

Against the papers: F1, 0-1, on records, no rotation, mean of the 3 seeds
(`exps/eval_spoonbill.py`). Level with or above the papers, except for-intake,
whose short bouts share windows with other behaviours. Their split shares fixes
between train and test; ours does not.

| F1, groups of Lok et al. 2025 | forage | walk | fly  | rest | beg  |
| ----------------------------- | ------ | ---- | ---- | ---- | ---- |
| Lok et al. 2025, 1.6 s        | 0.96   | 0.61 | 0.98 | 0.95 | 0.89 |
| ours, 1 s                     | 0.98   | 0.74 | 0.97 | 1.00 | 0.92 |

| F1, classes of Lok et al. 2023 | walk | search | for-intake (their ingest) |
| ------------------------------ | ---- | ------ | ------------------------- |
| Lok et al. 2023, best length   | 0.65 | 0.91   | 0.73                      |
| ours, 1 s                      | 0.81 | 0.90   | 0.59                      |

### Across species

The gull model, exp197 at its best epoch (`197_best.pth`; it has no epoch-4000
checkpoint), on all 5080 spoonbill segments (`exps/eval_cross_species.py`). The
last column counts the expected and the alternative class together, so
for-search there is Pecking or TerLoco; the count per class is in
`experiments_log.md`, Across species. Rest, alert, flight, for-handle and
for-intake get the expected gull class, preening the alternative SitStand;
walking less often, and for-search splits between Pecking and TerLoco.

| spoonbill label      | segments    | expected gull class (alternative) | % expected, best epoch | % expected or alternative, best epoch |
| -------------------- | ----------- | --------------------------------- | ---------------------- | ------------------------------------- |
| stand-rest           | 1357        | SitStand                          | 98.7                   | 98.7                                  |
| stand-preen          | 299         | - (SitStand)                      | -                      | 76.9                                  |
| sit-alert            | 62          | SitStand                          | 100.0                  | 100.0                                 |
| stand-alert          | 416         | SitStand                          | 93.0                   | 93.0                                  |
| fly-flap             | 185         | Flap, ExFlap, Manouvre            | 98.4                   | 98.4                                  |
| fly-soar             | 52          | Soar                              | 98.1                   | 98.1                                  |
| walk                 | 177         | TerLoco                           | 67.2                   | 67.2                                  |
| for-search           | 1929        | Pecking (TerLoco)                 | 51.7                   | 78.9                                  |
| for-handle           | 14          | Pecking                           | 100.0                  | 100.0                                 |
| for-intake           | 115         | Pecking                           | 100.0                  | 100.0                                 |
| stand-other          | 15          | - (SitStand)                      | -                      | 53.3                                  |
| stand-shake-feathers | 18          | - (SitStand)                      | -                      | 27.8                                  |
| drink                | 7           | SitStand (Pecking)                | 28.6                   | 28.6                                  |
| beg                  | 434         | not in the table                  | -                      | -                                     |
| **all scored**       | 4314 / 4646 |                                   | **75.8**               | **86.9**                              |

The spoonbill models on all 4338 gull segments, at epoch 4000, the last, mean
(min-max) of three seeds: exp207, 210, 211 without rotation, exp206, 208, 209
with (`exps/eval_cross_species.py`). Float and Boat have no spoonbill
counterpart. With rotation, more gull segments get the expected spoonbill class;
without, gull walking is mostly missed. Flight depends on the seed.

| gull class     | segments | expected spoonbill label (alternative)                                           | no rotation, % expected, epoch 4000 | no rotation, % expected or alternative, epoch 4000 | rotation, % expected, epoch 4000 | rotation, % expected or alternative, epoch 4000 |
| -------------- | -------- | -------------------------------------------------------------------------------- | ----------------------------------- | -------------------------------------------------- | -------------------------------- | ----------------------------------------------- |
| Flap           | 643      | fly-flap                                                                         | 61.1 (46.2-84.1)                    | 61.1 (46.2-84.1)                                   | 71.7 (48.8-96.7)                 | 71.7 (48.8-96.7)                                |
| ExFlap         | 38       | fly-flap                                                                         | 55.3 (31.6-78.9)                    | 55.3 (31.6-78.9)                                   | 64.0 (60.5-65.8)                 | 64.0 (60.5-65.8)                                |
| Soar           | 537      | fly-soar                                                                         | 43.7 (37.2-52.1)                    | 43.7 (37.2-52.1)                                   | 76.4 (75.2-77.1)                 | 76.4 (75.2-77.1)                                |
| SitStand       | 1502     | stand-rest, sit-alert, stand-alert, drink (stand-preen, -other, -shake-feathers) | 82.1 (72.3-88.2)                    | 92.1 (85.2-95.7)                                   | 85.6 (84.6-87.1)                 | 95.2 (94.0-96.6)                                |
| TerLoco        | 337      | walk (for-search)                                                                | 22.7 (12.5-38.9)                    | 29.1 (20.5-45.7)                                   | 2.3 (1.5-3.0)                    | 60.9 (60.5-61.1)                                |
| Manouvre       | 151      | fly-flap                                                                         | 12.4 (9.3-15.2)                     | 12.4 (9.3-15.2)                                    | 31.8 (11.3-58.9)                 | 31.8 (11.3-58.9)                                |
| Pecking        | 225      | for-search, for-handle, for-intake (drink)                                       | 63.6 (60.4-66.7)                    | 63.6 (60.4-66.7)                                   | 68.1 (63.1-74.2)                 | 68.1 (63.1-74.2)                                |
| **all scored** | 3433     |                                                                                  | 61.8 (60.7-63.5)                    | 66.7 (65.8-67.4)                                   | 69.6 (65.6-74.9)                 | 79.6 (75.5-84.7)                                |

### Both species in one model

Valid accuracy %, at epoch 4000, the last, for every run here
(`exps/eval_joint.py`); exp197 at its best epoch is in Gulls, labeled. Gull-only
and spoonbill-only models: mean (min-max) of 3 seeds. Joint models: one seed,
32984, each. Sets: 18 joint classes from the ecologist's map. 23 classes: one
per label, no map. Both joint models are below the single-species models, 23
classes the most.

| model                             | exp           | gull, 438 segments, % at epoch 4000 | spoonbill, 505 segments, % at epoch 4000 |
| --------------------------------- | ------------- | ----------------------------------- | ---------------------------------------- |
| gull-only model, rotation         | 199, 201, 202 | 93.99 (93.84-94.06)                 | -                                        |
| spoonbill-only model, rotation    | 206, 208, 209 | -                                   | 84.36 (83.96-84.55)                      |
| spoonbill-only model, no rotation | 207, 210, 211 | -                                   | 94.06 (93.27-94.65)                      |
| joint, sets, rotation             | 212           | 89.27                               | 84.16                                    |
| joint, sets, no rotation          | 213           | 91.32                               | 92.08                                    |
| joint, 23 classes, rotation       | 214           | 81.51                               | 71.68                                    |
| joint, 23 classes, no rotation    | 215           | 87.90                               | 87.13                                    |

At epoch 4000, the set models split the 1502 gull SitStand segments (train and
valid) into stand-rest, sit-alert and stand-alert: 952, 62 and 443 for exp213,
819, 0 and 606 for exp212 (`exps/eval_joint.py`). The ecologist says gulls do
not have rest and alert as separate behaviours, so this split means nothing for
gulls.

Where the 23-class models give a label a class of the other species, the most
frequent, at epoch 4000, over all segments, train and valid
(`exps/eval_joint.py`). With rotation the species mix more: 64 of 438 gull and
80 of 505 spoonbill valid segments get a class of the other species, against 30
and 32 without. The pairs that mix are those of the ecologist's map: rest, alert
and preening with SitStand, for-search with Pecking and TerLoco, fly-soar with
Soar.

| label                 | segments | exp214, rotation, epoch 4000                   | exp215, no rotation, epoch 4000               |
| --------------------- | -------- | ---------------------------------------------- | --------------------------------------------- |
| gull SitStand         | 1502     | stand-rest 254, stand-preen 59, stand-alert 28 | stand-rest 48, stand-preen 35, stand-alert 34 |
| gull TerLoco          | 337      | for-search 42, beg 12, walk 1                  | beg 4, stand-preen 4, walk 1                  |
| gull Pecking          | 225      | for-search 73, for-intake 15, stand-preen 11   | stand-preen 6, for-search 4                   |
| gull ExFlap           | 38       | fly-flap 10                                    | fly-flap 4                                    |
| spoonbill stand-rest  | 1357     | SitStand 234                                   | SitStand 12                                   |
| spoonbill stand-alert | 416      | SitStand 124                                   | SitStand 40                                   |
| spoonbill stand-preen | 299      | SitStand 29, Pecking 4                         | SitStand 23, Pecking 4                        |
| spoonbill fly-soar    | 52       | Soar 40                                        | Boat 1                                        |
| spoonbill walk        | 177      | SitStand 1, Float 1                            | TerLoco 5                                     |
| spoonbill for-search  | 1929     | Pecking 12, TerLoco 7, SitStand 5              | Soar 4, Pecking 3                             |
| spoonbill for-intake  | 115      | Pecking 5                                      | -                                             |

### Both species, coarse and per-species heads

One shared network, a coarse head on 4 groups and a fine head per species, with
a species token (`scripts/train_species_heads.py`). Three seeds per arm, mean
(min-max), all at epoch 4000, the last (`exps/eval_species_heads.py`).

| model                             | exp           | gull, fine % at epoch 4000 | gull, coarse % at epoch 4000 | spoonbill, fine % at epoch 4000 | spoonbill, coarse % at epoch 4000 |
| --------------------------------- | ------------- | -------------------------- | ---------------------------- | ------------------------------- | --------------------------------- |
| gull-only model, rotation         | 199, 201, 202 | 93.99 (93.84-94.06)        | 96.88 (96.35-97.26)          | -                               | -                                 |
| spoonbill-only model, rotation    | 206, 208, 209 | -                          | -                            | 84.36 (83.96-84.55)             | 95.97 (95.64-96.24)               |
| spoonbill-only model, no rotation | 207, 210, 211 | -                          | -                            | 94.06 (93.27-94.65)             | 99.41 (99.41-99.41)               |
| heads, rotation, token given      | 216, 218, 220 | 93.99 (93.84-94.06)        | 97.11 (96.58-97.49)          | 84.16 (83.17-85.94)             | 96.17 (96.04-96.44)               |
| heads, rotation, token dropped    | 216, 218, 220 | 93.84 (93.38-94.29)        | 96.96 (96.58-97.26)          | 83.89 (83.37-84.55)             | 96.37 (96.24-96.63)               |
| heads, no rotation, token given   | 217, 219, 221 | 93.91 (93.38-94.75)        | 96.19 (95.66-96.58)          | 93.93 (93.27-94.26)             | 99.01 (99.01-99.01)               |
| heads, no rotation, token dropped | 217, 219, 221 | 94.37 (94.06-94.75)        | 96.27 (95.89-96.80)          | 94.06 (93.86-94.26)             | 98.94 (98.81-99.01)               |

Fine accuracy is within the seed range of the single-species models, with the
species token given or dropped; coarse accuracy is close to theirs.

Gull segments read through the spoonbill head, token dropped, all 1502 SitStand
and 337 TerLoco segments, train and valid, at epoch 4000
(`exps/eval_species_heads.py`).

| exp | rotation | SitStand: stand-rest, stand-alert, sit-alert, stand-preen | TerLoco: walk, for-search |
| --- | -------- | --------------------------------------------------------- | ------------------------- |
| 216 | yes      | 846, 463, 0, 144                                          | 18, 177                   |
| 218 | yes      | 877, 434, 0, 158                                          | 5, 196                    |
| 220 | yes      | 890, 406, 0, 157                                          | 4, 224                    |
| 217 | no       | 956, 264, 131, 126                                        | 270, 5                    |
| 219 | no       | 980, 288, 65, 139                                         | 261, 5                    |
| 221 | no       | 386, 904, 69, 116                                         | 194, 11                   |

Without rotation, gull walking reads as spoonbill walk in all three runs. The
split of SitStand into rest and alert changes with the seed, and the ecologist
says gulls do not have rest and alert as separate behaviours.

### Brent geese, coarse head

The species-heads models on a third species, brent geese with neck collars,
species token dropped (`exps/eval_goose_heads.py`). Coarse accuracy %: the share
of goose segments given their expected coarse group, mean (min-max) of 3 seeds,
epoch 4000. Clean: Jan's clean labels; transition: his first labels, which also
hold the moments between behaviours. Drinking, antagonistic and foraging while
sitting have no expected group and are left out. Speed: the nearest GPS fix,
often minutes away; with speed 0 the numbers move by 0.2 points at most.

| label set                         | scored segments | rotation, exp216, 218, 220 | no rotation, exp217, 219, 221 |
| --------------------------------- | --------------- | -------------------------- | ----------------------------- |
| clean                             | 2811            | 74.1 (73.2-74.6)           | 44.7 (27.7-73.4)              |
| clean, no swimming or grooming    | 2449            | 84.5 (83.6-85.1)           | 46.4 (25.4-82.2)              |
| transition                        | 16233           | 81.1 (80.8-81.5)           | 45.7 (23.4-81.0)              |
| transition, no swimming, grooming | 14697           | 89.0 (88.8-89.4)           | 47.5 (21.5-88.7)              |

With rotation, foraging and walking get land active and resting mostly land
inactive. Swimming is never water and grooming is land active; per label in
`experiments_log.md`, Brent geese.

### Across species, coarse head

Every model on every species (`exps/eval_species_transfer.py`). Coarse accuracy
%: the share of a species' valid segments given their label's coarse group;
epoch 4000, species token dropped, mean (min-max) of 3 seeds, all trained with
rotation. Valid splits, the same for every model: gull 438 segments, spoonbill
505 (79 fixes), goose 1781 (3 videos, transition labels). One species: exp199,
201, 202 and exp206, 208, 209, fine class mapped to its group. Two or three
species: exp216-230. Unseen: the model never saw that species. Left out after
the split, in training and here, as they have no coarse group: spoonbill drink
(7 train segments) and goose Drinking, Antagonistic behaviour and Foraging
(sitting), 509 of 16,742 segments, 466 train and 43 valid
(`scripts/train_species_heads.py`). Goose, clean: Jan's clean labels of the same
goose videos, 213 segments in 2 of the 3 (the third has none), 141 of them
Grooming. Confusion matrices: `results/species_transfer/<row>.png`.

| trained on        | gull                     | spoonbill                | goose                    | goose, clean             |
| ----------------- | ------------------------ | ------------------------ | ------------------------ | ------------------------ |
| gull              | 96.9 (96.3-97.3)         | 89.8 (89.3-90.3), unseen | 71.7 (70.7-73.2), unseen | 16.3 (16.0-16.4), unseen |
| spoonbill         | 69.6 (65.1-73.5), unseen | 96.0 (95.6-96.2)         | 74.7 (73.6-75.5), unseen | 24.3 (23.9-24.4), unseen |
| gull + spoonbill  | 97.0 (96.6-97.3)         | 96.4 (96.2-96.6)         | 77.7 (76.9-78.1), unseen | 18.8 (17.8-19.2), unseen |
| gull + goose      | 95.1 (94.5-95.7)         | 86.1 (84.4-88.7), unseen | 82.1 (81.9-82.5)         | 24.3 (23.9-24.9)         |
| spoonbill + goose | 74.4 (73.1-76.3), unseen | 95.2 (94.5-95.6)         | 82.6 (82.2-83.2)         | 23.6 (22.1-26.3)         |
| all three         | 96.1 (95.7-96.3)         | 96.0 (95.8-96.2)         | 81.8 (81.4-82.1)         | 23.8 (22.5-24.4)         |

- Geese in training raise goose accuracy from 77.7% to about 82%, and send 31-44
  of 150 swimming segments to water instead of none.
- Adding a species costs the others at most about 2 points.
- More species do not always carry over better: geese help spoonbill models on
  gulls, and hurt gull models on spoonbills.
- The clean goose column is low because Grooming, expected land inactive here,
  goes to land active: Jan's own files call Grooming Active (next table).

### Across species, coarse head, Jan's goose groups

The same, with the goose coarse groups of Jan's files (`COARSE_JAN` of
`scripts/train_species_heads.py`): Grooming, Drinking, Antagonistic behaviour
and Foraging (sitting) land active, so no goose label is left out: goose 1824
valid segments, goose clean 217. New runs: geese only exp231-233, all three
exp234-236; "all three, first groups" is exp222-224, scored by these groups
(`exps/eval_species_transfer.py`, `table` jan). Confusion matrices:
`results/species_transfer_jan/<row>.png`.

| trained on              | gull                     | spoonbill                | goose                    | goose, clean             |
| ----------------------- | ------------------------ | ------------------------ | ------------------------ | ------------------------ |
| gull                    | 96.9 (96.3-97.3)         | 89.8 (89.3-90.3), unseen | 77.8 (76.6-79.2), unseen | 62.5 (60.4-65.4), unseen |
| spoonbill               | 69.6 (65.1-73.5), unseen | 96.0 (95.6-96.2)         | 80.6 (78.8-81.5), unseen | 71.9 (70.0-73.7), unseen |
| gull + spoonbill        | 97.0 (96.6-97.3)         | 96.4 (96.2-96.6)         | 84.5 (83.4-85.0), unseen | 71.1 (69.6-73.3), unseen |
| all three, first groups | 96.1 (95.7-96.3)         | 96.0 (95.8-96.2)         | 86.9 (86.6-87.3)         | 63.1 (60.8-67.7)         |
| goose                   | 48.7 (48.6-48.9), unseen | 84.7 (83.8-85.3), unseen | 87.5 (87.3-87.8)         | 63.7 (62.2-65.4)         |
| all three               | 95.7 (95.4-95.9)         | 95.9 (95.8-96.0)         | 88.2 (87.9-88.5)         | 70.8 (70.0-71.4)         |

Swimming segments given water, of the 150 transition and the 20 clean ones in
the goose valid videos, per run (from the confusion matrices):

| trained on                        | transition, of 150 | clean, of 20 |
| --------------------------------- | ------------------ | ------------ |
| gull + spoonbill (216, 218, 220)  | 0, 0, 0            | 0, 0, 0      |
| all three, first groups (222-224) | 31, 42, 44         | 9, 7, 10     |
| all three (234-236)               | 22, 27, 15         | 5, 5, 1      |
| goose (231-233)                   | 38, 35, 36         | 8, 6, 7      |

- With Jan's groups, all three species score highest on geese, 88.2%, and keep
  gulls and spoonbills at 96%.
- Geese alone give the most swimming to water, yet only about a quarter: gull
  and spoonbill water (still floats, boats) pulls goose swimming away, but the
  goose swimming data itself is the larger limit.
- The clean goose test set is too small and one-sided to rank models: 217
  segments, 141 of them Grooming, mostly on the water.

## Done

- Labeled data: one pipeline, `starts.csv`, 4,338 segments
  (`scripts/data/prepare_labeled_data.py`).
- Unlabeled gull data: 24.6 million segments from 186 devices, in Parquet
  (`exps/inspect_unlabeled_data.py`).
- `BirdModelSmallDilated` replaced `BirdModel` (exp194): its receptive field
  covers the whole segment.
- Rotation augmentation (exp195), then batched on the GPU: 47 min to 5 min per
  run (exp196).
- Magnitude channels (exp197), the working model.
- Label-free checks on unlabeled data (`exps/eval_unlabeled.py`).
- Label noise: 26 segments whose GPS speed contradicts their label, dropped in
  `starts_clean.csv` (4,312 segments). Compared over 3 seeds (exp198-204), and
  for reliance on speed (`exps/speed_reliance.py`).
- IMU calibration estimated from the data, for tags without stored values
  (`behavior/data.py::acc_calibrate`). Ornitela bursts take the nearest GPS fix.
- Spoonbills: data counted, training file built, exp205-211, scored against the
  two papers.
- Across species: exp197 on spoonbill data, exp206-211 on gull data, scored with
  an ecologist's label map (`exps/eval_cross_species.py`).
- Both species in one model: on the ecologist's joint classes (exp212-213), and
  on 23 classes, one per label (exp214-215), `scripts/train_joint.py`.
- Both species, a coarse head and a fine head per species, with a species token
  (exp216-221, `scripts/train_species_heads.py`).
- Brent geese: labeled segments from video
  (`scripts/data/prepare_brent_goose_data.py`), and the species-heads models
  scored on them (`exps/eval_goose_heads.py`).
- Three species: geese added to the species-heads models (exp222-230), every
  model scored on every species (`exps/eval_species_transfer.py`).
- Jan's goose groups and the clean labels as a test: geese only and all three
  (exp231-236).

## TODO

Pretraining:

- **A model for several species.** Pretrain a larger, longer-context model on
  unlabeled bursts of several species, then fine-tune only the last layer per
  species with few labels. Fixes are minutes apart, so treat the data as
  separate bursts, not one continuous signal. `exps/chronos2.py` and
  `exps/moment_test.py` extract frozen foundation-model features; no result is
  recorded yet.

Spoonbills:

- **Orientation test.** Run the orientation test of `exps/eval_labeled.py` on
  the runs without rotation, to see how much robustness to the tag's mounting
  they gave up. That script must first learn `split_by` and the spoonbill names.
- **for-intake** (F1 0.59 on records, the paper 0.73). Try a shorter input (the
  2023 paper is best at 0.4 s), or train on windows that hold two behaviours.
- **Class-balanced F1 without a class.** It is NaN when a class has no valid
  segment (drink). Skip such a class instead.

Both species, in one model:

- **A third species.** Run the species-heads model with the token dropped on
  another species, such as the unlabeled crab plover bursts.

Brent geese:

- **Swimming.** Even geese alone give only about a quarter of goose swimming to
  water (exp231-233). All swimming comes from one goose on one morning, 9 Oct
  2024, and much transition "swimming" is grooming on the water: ask for clean
  swimming labels of other geese and days.
- **Without gull Boat.** All three species without Boat, if more swimming data
  is not coming: a test of the pull of gull water on goose swimming.

Gulls:

- **Recover walking under rotation.** Trained with rotation, the model reads
  walking less well: walking shows in the direction of the tag (body upright,
  swaying sideways), and rotation hides directions. Estimate the gravity
  direction of each burst, rotate the burst so gravity points down, and train on
  these axes. Why: "Lengths cannot restore directions" in `lesson_learned.md`.
- **Magnitude channels without rotation**, a counterpart of exp194.
- **Revisit exp197 against the clean-label models** when a second logger, or
  more ExFlap data, can settle it.
- **Test on a real second logger**, not a synthetic rotation of the first.
- **Label about 200 segments of a new bird**, the only way to get a real
  accuracy there.
- **Run the place and flicker checks on every new deployment.**
- **Other things that change the signal besides behaviour**: where the tag sits
  on the bird, wind, hitting the water. Measure how much each moves the
  predictions.
- **Decide the Ornitela x/y swap** for data that comes through the database
  (`docs/methods.md`, Also to know). `get_data` does not swap for now.

Bugs not fixed yet:

- `behavior/data.py::load_csv_pandas` timestamps are 1000x too small under
  pandas 3 (`lesson_learned.md`).
- `behavior/data.py::prepare_train_valid_dataset` gives one transform to both
  the train and the eval dataset, so an augmentation would also change the eval
  data.

## Dropped

The reasons are in `lesson_learned.md`.

- The model without rotation (exp194) as the working model: it is wrong on a tag
  mounted another way.
- The clean labels (exp200-204) for the working model.
- Jitter, scaling, time and magnitude warp (exp126-130): all below no
  augmentation.
- Label-noise rules on the accelerometer shape: too many false flags. Only the
  GPS-speed rules are kept.
- `BirdModelWideRF` (exp193): 1.14 points below `BirdModelSmallDilated`.
- Mean-entropy maximization (con3, con4): it lowers the accuracy on the common
  classes.
- One class set for both species (exp212-215), with the ecologist's sets or 23
  classes: below the single-species models, where a fine head per species
  (exp216-221) is not. The revised set map is not needed.
- Splitting gull SitStand into rest and alert: the ecologist says gulls do not
  have them as separate behaviours.
