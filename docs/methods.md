# Methods

How raw data becomes the segments the model sees, from the UvA-BiTS database and
from Ornitela files, and how the model is trained.

Words used below are those of the Terms table of `docs/descriptions.md`:

- **record**: one IMU reading x, y, z, one row, with the GPS speed of its fix.
- **fix**: one GPS timestamp of one device, in whole seconds, with one position
  and speed.
- **burst**: the IMU side of a fix, its records. In the database each record has
  the fix time and an `index`, its place in the burst. The labeled data is
  measured at 20 Hz.
- **segment**: 20 consecutive records (1 s), the model input: IMU x, y, z in g,
  plus the GPS 2D speed of the fix in m/s, copied to all 20.

## Database data (UvA-BiTS)

Rules 1-6 run at download, in `behavior/data.py::get_data`. Rules 7-9 run when a
CSV is loaded, for this data and for the Ornitela data below.

[Gulliver](https://github.com/fkariminejadasl/gulliver-behaviour-classifier)
gets this data already downloaded and calibrated, with a timestamp per IMU
record instead of an index. *Gulliver* says what a rule becomes there.

At download:

1. **Calibration.** Each axis goes from raw counts to g:
   `(raw - offset) / sensitivity`, rounded to 8 decimals (`raw2meas`,
   `calibrate_imu_data`). The values come from `gps.ee_tracker_limited`
   (`fetch_calibration_data`).
   - A device with no values there, or a missing or NaN value, is calibrated
     from its own IMU data in the requested time range (`estimate_calibration`,
     a translation of Eldar Rakhimberdiev's R code):
     - the static records are found (`detect_static`, over 2 s around each
       record);
     - with at least 300 of them, one scale for all axes, or an offset and a
       scale per axis if they cover enough postures (`acc_calibrate`). On a bird
       they rarely do, so it is usually one scale (see Calibrating a tag off the
       bird). 300 is the R default `min_static`, 15 s at 20 Hz. R gives no
       reason for it, and it was not tested here;
     - with fewer, as for a single burst, no offset and a scale of 1058.8, the
       mean of 5 Ornitela tags. A scale fitted on one burst would set its own
       magnitude to 1 g.
     - For devices without stored calibration, `get_data` re-estimates it on
       every call, so one bird can get different scales depending on the time
       range asked.
   - *Gulliver*: already done.
2. **No missing values.** A GPS fix without `speed_2d` is dropped
   (`fetch_gps_data`). An IMU record with x, y or z missing is dropped
   (`fetch_imu_data`).
   - *Gulliver*: drop the same rows.
3. **Indices start at 0.** If the first record returned has index 1, every index
   is lowered by 1 (`calibrate_imu_data`). Only that first record is checked.
   - *Gulliver*: not needed.
4. **Records are consecutive.** A run goes on while each index is the one before
   plus 1. A missing record ends it: index 4 followed by 6 splits the burst in
   two (`identify_and_process_groups`).
   - *Gulliver*: the next record is one period later (50 ms at 20 Hz), within
     the same fix.
5. **Cut into segments of 20 records.** A run shorter than 20 is dropped. A
   longer run is cut into segments from its first record, and the rest is
   dropped. Example: a burst of 50 records (0-49) missing index 4 keeps 5-24 and
   25-44, and drops 0-3 and 45-49 (`identify_and_process_groups`).
   - *Gulliver*: the same.
6. **GPS and IMU match.** A segment is kept only if a GPS fix has the same time,
   to the second. Its speed (and latitude, longitude, altitude, temperature) is
   copied to every record of the segment. A fix even 1 s away is not used. If
   two fixes match, the first is used (`match_gps_to_groups`).
   - *Gulliver*: match on the fix time. After rule 5 a segment can start after
     record 0, so its first timestamp can be later than the fix.

At load time (`behavior/data.py::load_csv_pandas` for training; the same lines
are in `exps/inspect_unlabeled_data.py::curate_data` and
`scripts/data/bird_behavior_app_data.py::infer_save_app_data`):

7. **GPS speed below 30 m/s.** Faster rows are dropped. All records of a burst
   share one speed, so whole bursts go. Above 30 m/s the speed is sensor error:
   raw speeds reach 521 m/s on the unlabeled data
   (`exps/inspect_unlabeled_data.py`). No labeled segment is that fast.
8. **IMU clipped to [-2, 2] g.** This bounds outliers: raw IMU reaches 15.75 g
   on the unlabeled data, and 782 of 86,760 labeled rows are outside.
9. **GPS speed divided by 22.3012351755624**, the largest speed in the labeled
   data, so it lies in about [0, 1] (`behavior/data.py::BirdDataset`).
   - *Gulliver*: rules 7-9 the same, with this same number. Do not divide by the
     largest speed of the new data: the model learned this scale.

Also to know:

- `get_data` does not check the sampling rate. A burst at another rate passes
  every rule, but 20 records are then not 1 s.
- **Ornitela x and y: decided later.** Ornitela data will come either into the
  database, already swapped to the UvA-BiTS axes, or as a file, not swapped
  (rule 4 below swaps those). Which one is a future decision. For now `get_data`
  does not swap them. The calibration does not depend on it: it works on the
  axes as stored.
- Labeled data: `get_data` runs once per labeled fix
  (`behavior/data_processing.py::get_s_j_w_m_data_from_database`). Each bout is
  then cut into segments of 20 records from its first record, as in rule 5
  (`behavior/data_processing.py::slice_from_first_label`), giving `starts.csv`.
  The full pipeline is in `docs/descriptions.md`, Labeled data.

### Calibrating a tag off the bird

An offset and a scale per axis need the tag still in several orientations. A
bird rests in too few, so this is best done before deployment. This is
reasoning, not something tested here.

- **Six positions:** each axis pointing down, then up, each held still for about
  10-30 s. Records within 1 s of a turn are not found static (their 2 s span
  holds the turn), and 300 still records are needed in total.
- **Per axis:** pointing up, it reads `b + s`; pointing down, `b - s` (or the
  reverse, by the sign convention of the device). So `s = (up - down) / 2` and
  `b = (up + down) / 2`. The other two axes read about their offset b (0 g).
- **Exact positions are not needed.** The fit only asks for a length of 1 g at
  every still moment, so clearly different orientations are enough. Six are the
  easiest to do and to check.
- **Example:** Tamar Lok's recording,
  `~/Downloads/bird/screenshots/imu_calibration_plot.png`: about 40 minutes
  still, then several turns.
- **Store the six values** in `gps.ee_tracker_limited`, in the order
  `x_o, x_s, y_o, y_s, z_o, z_s`. `get_data` then uses them and estimates
  nothing.

## Ornitela data

`scripts/data/bird_behavior_app_data.py::prepare_calibrated_app_data`. The input
is one calibrated CSV with GPS rows and IMU rows (`datatype` GPS or SENSORS).
The IMU is already in g. There is no index. Usually a GPS row is followed by the
IMU rows of one burst, 0-2 s later.

1. **A burst is the IMU rows of one device with the same time.** Only whole
   segments of 20 records are kept: 45 rows give 40 (two segments), 15 rows give
   none. Rows are indexed from 0. Without an index, a missing record cannot be
   found.
2. **Each burst takes the GPS fix nearest in time**, at most 2 s before or
   after. It gets the fix's speed, latitude, longitude and altitude. Only fixes
   of the same device count, and not fixes at latitude 0 and longitude 0. A
   burst with no fix within 2 s is dropped.
3. **Example.** With fixes at -2, -1, 0, +1 and +2 s, the burst takes the fix at
   0 s. With fixes only at -1 and +1 s, it takes the earlier one, at -1 s.
4. **x and y are swapped**, to match the UvA-BiTS axes of the labeled data: the
   model's x is Ornitela `y_g`, and its y is `x_g`.
5. **Speed from km/h to m/s**: divide by 3.6.

Then rules 7-9 apply, as for the database data (`prepare_app_class_data`).
`scripts/data/merge_simon_data.py::load_calibrated_rows` uses the same rules
1-5. `check_consecutive_gps_sensor_time_diff`, in the same script, prints how
far apart each fix and the next SENSORS row are.

## Spoonbill data

`scripts/data/prepare_spoonbill_data.py`. The input is the released spoonbill
data of two papers, already in g and m/s, with an index per record
(`docs/descriptions.md`, Spoonbill data).

1. **Labels are mapped first.** Begging labels get the second paper's map, beg
   the new code 17. Then each bout is cut into segments of 20 records from its
   first record, as in rule 5.
2. **A record listed twice in one fix is dropped**, both copies.
3. **Only complete segments are kept**: no missing x, y, z or speed.
4. **Indices start at 0.** The begging file starts at 1, so its index is lowered
   by 1.

Then rules 7-9 apply when the CSV is loaded, as for the database data.

## Brent goose data

`scripts/data/prepare_brent_goose_data.py`. The input is raw Ornitela files of
three neck-collar tags and video labels (`docs/descriptions.md`, Brent goose
data).

1. **Calibration**: one scale per tag, from its still records (`acc_calibrate`,
   scale_only), no offset.
2. **x and y are swapped**, as Ornitela rule 4.
3. **Video time to UTC**: the video start (CEST) - 2 h + 1 s.
4. **Each bout is cut into segments of 20 records** from its first record, as in
   rule 5. Records are 50 ms apart, and the tag clock sometimes adds 10 ms; a
   missing record shows as a gap of 100 ms or more. So a gap over 60 ms ends a
   run.
5. **Speed**: each segment takes the GPS fix nearest its first record, km/h to
   m/s. The Ornitela rule asks for a fix within 2 s, but while recording
   continuously the tags fixed GPS once every 300 s
   (`scripts/data/prepare_brent_goose_data.py`), so the fix can be minutes away
   (`gps_gap_s`). `exps/eval_goose_heads.py` can also set the speed to 0, or
   keep only segments with a fix within 2 s (`speed`).

Then rules 7-9 apply, in `exps/eval_goose_heads.py`.

## Model

`behavior/model.py::BirdModelSmallDilated`. The working model is exp197.

- Input: one segment, channels x 20 records. 4 channels (IMU x, y, z, GPS
  speed), or 7 with `add_magnitudes=True`. The 3 extra channels are lengths of
  the acceleration vector, which a rotation does not change
  (`behavior/data.py::add_magnitude_features`):
  - `mag`: the total acceleration.
  - `dyn_mag`: the acceleration minus its segment mean, so gravity and posture
    are removed. This is VeDBA (vectorial dynamic body acceleration).
  - `jerk_mag`: the change from one record to the next.
- Three 1-D convolutions, kernel 5, 20 channels, dilation 1, 2 and 3. Each is
  followed by GroupNorm (4 groups) and GELU. The receptive field is 25 records,
  so each output sees the whole segment.
- The 20 time steps are pooled into the mean, max and standard deviation of each
  channel (60 numbers). Then dropout 0.15 and one linear layer to the 9 classes.
- 5,129 parameters with 4 channels, 5,429 with 7.

## Training

`scripts/batch_train_supervised.py::main`. The settings are `base_config` and
`experiments` under `if __name__ == "__main__":`.

- Data: `starts.csv`, 4,338 labeled segments, 9 classes (Other removed). Split
  90/10 within each class (`behavior/utils.py::stratified_split`, seed 32984):
  3,900 train, 438 valid.
- Loss: cross-entropy, no class weights.
- Optimizer: AdamW, learning rate 3e-4, weight decay 1e-2. The learning rate is
  multiplied by 0.1 after epoch 2,000 (StepLR). 4,000 epochs, all train segments
  in one batch.
- Augmentation, train set only: each segment gets a new random 3D rotation of
  IMU x, y, z every epoch; GPS is not touched
  (`behavior/data_augmentation.py::BatchRandomRotation3D`). The way a logger
  sits on a new bird is unknown, so the model should not depend on it.
- Checkpoint: the epoch with the best valid accuracy, `<exp>_best.pth`.
  `save_final=True` also keeps epoch 4,000.
- About 5 minutes on the laptop GPU (exp197: 4m56s).
- Results: `docs/status.md`.
- Spoonbill, exp205-207: the same recipe on `spoonbill_starts.csv`, 14 classes.
  `label_names` gives the class names. exp206 and exp207 split by fix
  (`split_by`), so a fix is all train or all valid: 4,575 train and 505 valid
  segments. exp207 has no augmentation (`augment` False). exp208-211 repeat
  exp206 and exp207 at seeds 1234 and 5678, the split held still (`split_seed`
  32984).
- Both species, exp212-213: `scripts/train_joint.py`, the same recipe on gulls
  and spoonbills together, 8,475 train segments in one batch. The model has 18
  joint classes, and each species label is the set of joint classes it can be.
  The loss is minus the log of the probability summed over that set, so inside
  the set the model chooses freely. Each species keeps its own split. About 40 s
  per run.
- Both species, exp214-215: the same, but 23 classes, one per gull and spoonbill
  label. Each set holds one class, so the loss is the plain cross-entropy.
- Both species, exp216-221: `scripts/train_species_heads.py`, the same recipe,
  with three heads on the shared features: a coarse head on 4 groups shared by
  both species, and a fine head per species. Loss: the coarse cross-entropy plus
  the cross-entropy of the segment's own fine head. A species token, two
  constant input channels, is dropped for half of the training segments. drink,
  7 segments, is left out.
- With brent geese, exp222-230: the same, with rotation, on all three species
  (exp222-224), gull and goose (225-227), or spoonbill and goose (228-230),
  chosen by `species_used`. Geese, transition labels, are split by video: 28
  videos train, 3 valid. Goose Drinking, Antagonistic behaviour and Foraging
  (sitting), 509 segments, are left out after the split, as drink. The full
  batch holds up to 22,920 train segments.
- Jan's goose groups, exp231-236: the same, but with the coarse groups of Jan's
  files (`COARSE_JAN`), so those four goose labels are land active and only
  drink is left out. Geese only (exp231-233) or all three species (234-236).
- The set loss, by example. A gull SitStand segment has the set stand-rest,
  sit-alert, stand-alert, drink, and its loss is -log(p(stand-rest) +
  p(sit-alert) + p(stand-alert) + p(drink)). stand-rest 0.9 gives the same loss
  as stand-rest 0.5 and stand-alert 0.4: the sum is 0.9 both times. So the loss
  only pushes the segment away from classes outside the set; the spoonbill
  segments, labeled stand-rest or stand-alert, decide which one wins. A set of
  one class, such as gull Flap, is the usual cross-entropy, -log p(Flap).
