import csv
import gc
import json
import os
import time
import warnings
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Union

import matplotlib.pylab as plt
import numpy as np
import pandas as pd
import psycopg2
import torch
from scipy.optimize import minimize
from torch.utils.data import DataLoader, Dataset, random_split

"""
about data:
Per location, there is 20 accelaration measurements and the time stamp and gps speed are the same
for that location. For now, I use accelarations and gps speed as features (4 features). 
I might encode time stamps as a 5th feature. I think I need to sort them. the 
naive way might not work.

all_measurements = N x L X C = 1420 x 20 x 4 (train), train/valid/test:1402/1052/1051=3505 (old), ~3468 (new)

[  0,   1,   2,   3,   4,   5,   6,   7,   8,   9] # classes
[268,   4, 203,  63, 235, 352, 126,  10,  60,  81] # train
[192,  13, 146,  60, 142, 280, 100,   6,  51,  62] # valid
[174,  21, 152,  53, 181, 262,  92,   9,  40,  67] # test
[634,  38, 501, 176, 558, 894, 318,  25, 151, 210] # total old
[657,  45, 505, 178, 563, 808, 305,  28, 143, 155] # total new 
[657,  45, 505, 178, 563, 817, 345,  28, 143, 184] # total new with 0 confidence

Flight
	0=Flap=634
	1=ExFlap=38
	2=Soar=501
	8=Manouvre/Mixed=151
Float
	4=Float=558
Sit-Stand
	5=SitStand/Stationary=894
	3=Boat=176
Terrestrial locomotion
	6=Terloco/Walk=318
	9=Pecking/Peck=210 (paper=209)
Other
	7=Other=25

9=Pecking (in new data, pecking replaced by):
    10=Looking_food
    11=Handling_mussel
    13=StandForage

# imu-gps stats
[-3.41954887, -3.03254572, -2.92030075,  0.        ] min
[ 2.68563855,  2.93441769,  3.23596358, 22.30123518] max -> 1
[-0.03496432, -0.10462683,  0.97874294,  4.00891258] mean -> 0.17976191
[0.34833199, 0.1877568 , 0.33700332, 5.04326992] std -> 0.22614308

labels: portion of N
{'SitStand': 352, 'Flap': 268, 'Float': 235, 'Soar': 203, 'TerLoco': 126, 'Pecking': 81, 'Boat': 63, 'Manouvre': 60, 'Other': 10, 'ExFlap': 4}
labels: percentage
{'SitStand': 25.1, 'Flap': 19.1, 'Float': 16.7, 'Soar': 14.4, 'TerLoco': 8.9, 'Pecking': 5.7, 'Boat': 4.4, 'Manouvre': 4.2, 'Other': 0.7, 'ExFlap': 0.2}
device_ids: portion of N
{608: 85, 805: 281, 806: 36, 871: 25, 781: 12, 782: 302, 798: 68, 754: 21, 757: 112, 534: 180, 533: 32, 537: 42, 541: 70, 606: 136}
time stamps:
[datetime.fromtimestamp(time/1000, tz=timezone.utc).strftime('%Y-%m-%d %H:%M:%S') for time in time_stamps]
labels:ids:
{0: 'Flap', 1: 'ExFlap', 2: 'Soar', 3: 'Boat', 4: 'Float', 5: 'SitStand', 6: 'TerLoco', 7: 'Other', 8: 'Manouvre', 9: 'Pecking'}
{'ExFlap', 'Soar', 'Float', 'Manouvre', 'Pecking', 'SitStand', 'Flap', 'Other', 'TerLoco', 'Boat'}
labels: ids, label: percentage, ids: percentage
{'Boat': 3, 'ExFlap': 1, 'Flap': 0, 'Float': 4, 'Manouvre': 8, 'Other': 7, 'Pecking': 9, 'SitStand': 5, 'Soar': 2, 'TerLoco': 6}
{'Boat': 0.044, 'ExFlap': 0.002, 'Flap': 0.191, 'Float': 0.167, 'Manouvre': 0.042, 'Other': 0.007, 'Pecking': 0.057, 'SitStand': 0.251, 'Soar': 0.144, 'TerLoco': 0.089}
{0: 0.191, 1: 0.002, 2: 0.144, 3: 0.044, 4: 0.167, 5: 0.251, 6: 0.089, 7: 0.007, 8: 0.042, 9: 0.057}

label_to_ids = bd.map_label_id_to_label(label_ids, labels)[1]
label_counts = bd.get_stat_len_measures_per_label(all_measurements, labels)
label_pers = {k:int((v/sum(label_counts.values()))*1000)/1000 for k, v in label_counts.items()}

label_to_ids = dict(sorted(label_to_ids.items(), key=lambda x: x[0]))
label_pers = dict(sorted(label_pers.items(), key=lambda x: x[0]))
id_pers = dict(zip(label_to_ids.values(), label_pers.values()))
id_pers = dict(sorted(id_pers.items(), key=lambda x: x[0]))
"""


def count_labels(label_ids):
    count = []
    for i in range(0, 10):
        count.append(sum([1 for label in label_ids if label == i]))
    return count


def get_labels_weights(label_ids):
    # Here is weights for loss calculation. I can also do sample weights in WeightedRandomSampler.
    label_ids = np.array(label_ids)
    max_id = label_ids.max() + 1
    class_weights = np.zeros(max_id, dtype=np.float32)
    for i in range(max_id):
        class_weights[i] = np.float32(1 / (label_ids == i).sum())
    return class_weights


def plot_measurements_per_label(labels, all_measurements, uniq_label="Soar"):
    label_measurs = []
    for label, measur in zip(labels, all_measurements):
        if label == uniq_label:
            label_measurs.extend(measur)
    label_measurs = np.array(label_measurs)
    fig, axs = plt.subplots(3, 1)
    plt.suptitle(uniq_label, x=0.5)
    [axs[i].plot(label_measurs[:, i], "*") for i in range(3)]
    plt.show(block=False)


def plot_data_distribution(all_measurements):
    data = all_measurements[..., :3].reshape(-1, 3).copy()
    ndata = (data - data.min(0)) / (data.max(0) - data.min(0))
    fig, axs = plt.subplots(3, 1)
    plt.suptitle("data", x=0.5)
    [axs[i].plot(data[:, i], "*") for i in range(3)]
    plt.show(block=False)
    fig, axs = plt.subplots(3, 1)
    plt.suptitle("normalized data", x=0.5)
    [axs[i].plot(ndata[:, i], "*") for i in range(3)]
    plt.show(block=False)


def plot_some_data(labels, label_ids, device_ids, time_stamps, all_measurements):
    unique_labels = set(labels)
    len_data = all_measurements.shape[0]
    inds = np.random.permutation(len_data)
    data = all_measurements
    all_measurements = (data - data.min(0)) / (data.max(0) - data.min(0))
    for unique_label in unique_labels:
        n_plots = 0
        for ind in inds:
            if labels[ind] == unique_label:
                ms_loc = all_measurements[ind]
                # fig, axs = plt.subplots(1, 4)
                # axs[0].plot(ms_loc[:, 0], "-*")
                # axs[1].plot(ms_loc[:, 1], "-*")
                # axs[2].plot(ms_loc[:, 2], "-*")
                # axs[3].plot(ms_loc[:, 3], "-*")
                # plt.suptitle(
                #     f"label:{labels[ind]}_{label_ids[ind]}_device:{device_ids[ind]}_time:{time_stamps[ind]}",
                #     x=0.5,
                # )

                fig, ax = plt.subplots(1, 1)
                ax.plot(ms_loc[:, 0], "r-*", ms_loc[:, 1], "b-*", ms_loc[:, 2], "g-*")
                plt.title(
                    f"label:{labels[ind]}_{label_ids[ind]}_device:{device_ids[ind]}_time:{time_stamps[ind]}"
                )

                plt.show(block=False)
                n_plots += 1
                if n_plots == 10:
                    break
        plt.waitforbuttonpress()
        plt.close("all")


def get_stat_len_measures_per_label(all_measurements, labels):
    unique_labels = set(labels)
    stats = dict([(unique_label, 0) for unique_label in unique_labels])
    for ind in range(len(all_measurements)):
        stats[labels[ind]] += 1
    return stats


def get_stat_device_ids_lengths(device_ids):
    """Per bird it says how many times the measurements are recorded.
    e.g. for id=608 has 85 recordings with the same id.
    So for 20 measurements per location, there is 20 x 85 measurements.
    """
    unique_device_ids = set(device_ids)
    stats = dict([(unique_device_id, 0) for unique_device_id in unique_device_ids])
    for id_ in unique_device_ids:
        same_ids = [device_id for device_id in device_ids if device_id == id_]
        stats[id_] = len(same_ids)
    return stats


def map_label_id_to_label(label_ids, labels):
    ids_labels = dict()
    labels_ids = dict()
    for label_id, label in zip(label_ids, labels):
        ids_labels[label_id] = label
        labels_ids[label] = label_id
    return ids_labels, labels_ids


def get_per_location_measurements(item):
    measurements = []
    for measurement in item:
        measurements.append(
            [
                measurement["x"],
                measurement["y"],
                measurement["z"],
                measurement["gpsSpeed"],
            ]
        )
    return measurements


def read_json_data(json_path: Union[Path, str]):
    with open(json_path, "r") as rfile:
        data = json.load(rfile)

    labels = []
    label_ids = []
    device_ids = []
    time_stamps = []
    all_measurements = []
    for item in data:
        label = item["labelDetail"]["description"]
        label_id = item["labelDetail"]["labelId"] - 1  # change it to zero based
        device_id = item["gpsRecord"]["deviceId"]
        time_stamp = int(item["gpsRecord"]["timeStamp"] / 1000)
        if (
            "measurements" not in item["gpsRecord"]
            or not item["gpsRecord"]["measurements"]
        ):
            measurements = []
        else:
            measurements = get_per_location_measurements(
                item["gpsRecord"]["measurements"]
            )
        labels.append(label)
        label_ids.append(label_id)
        device_ids.append(device_id)
        time_stamps.append(time_stamp)
        all_measurements.append(measurements)
    all_measurements = np.array(all_measurements)
    return labels, label_ids, device_ids, time_stamps, all_measurements


def add_magnitude_features(data: np.ndarray) -> np.ndarray:
    """N x L x 4 (acc x, y, z, GPS speed) -> N x L x 7, three channels appended.

    All three are norms of an acceleration vector, so all three are exactly
    invariant under a rotation shared by the whole segment -- which is what
    `RandomRotation3D` applies. The rotation augmentation therefore leaves them
    alone, and they hand the model the invariant it would otherwise have to
    learn from the augmentation. None of them is reconstructable by a 1-D conv
    stack, which can only take linear combinations across channels.

      mag      ||a_t||, total acceleration regardless of direction. ~1 g when
               the bird is still, since only gravity is left.
      dyn_mag  ||a_t - mean_t(a)||, motion after the static (gravity + posture)
               component is removed. This is VeDBA (Vectorial Dynamic Body
               Acceleration, the standard movement-intensity measure in
               bio-logging) taken over the segment mean; a 20-record segment is too
               short for the running mean it is usually computed with.
      jerk_mag ||a_t - a_{t-1}||, how abruptly the acceleration changes. Per
               sample, not per second: multiply by 20 Hz for g/s.

    `jerk_mag` is undefined at t=0 and gets the t=1 value. Padding it with zero
    instead would put a "no motion" record in every segment and pull the channel's
    time mean and max down for exactly the classes it is meant to separate.
    """
    acc = data[:, :, :3]
    mag = np.linalg.norm(acc, axis=2)
    dyn_mag = np.linalg.norm(acc - acc.mean(axis=1, keepdims=True), axis=2)
    jerk_mag = np.linalg.norm(np.diff(acc, axis=1), axis=2)  # L-1 long
    jerk_mag = np.concatenate([jerk_mag[:, :1], jerk_mag], axis=1)  # edge-replicate
    return np.concatenate([data, np.stack([mag, dyn_mag, jerk_mag], axis=2)], axis=2)


class BirdDataset(Dataset):
    def __init__(
        self,
        all_measurements: np.ndarray,  # NxLxC
        ldts: np.ndarray = None,  # Nx3
        transform=None,
        channel_first=True,
        add_magnitudes=False,
    ):
        """
        dtype: all_measurements np.float32
        dtype: ldts np.int64 or None (if no labels are provided)
        :param channel_first: If True, data is returned in CxL format (channel-first). Otherwise, LxC (channel-last).
        :param add_magnitudes: If True, append the three rotation-invariant
            channels of `add_magnitude_features`, giving 7 channels instead of 4.
        """
        self.data = all_measurements.copy()  # NxLxC C=4
        if add_magnitudes:
            self.data = add_magnitude_features(self.data)
        # normalize gps speed by max
        self.data[:, :, 3] = self.data[:, :, 3] / 22.3012351755624
        # mean  = self.data.mean(axis=(0,1))                      # [C]
        # std = np.maximum(self.data.std(axis=(0,1)), 1e-6)
        # self.data = (self.data - mean[None, None, :]) / (std[None, None, :] + 1e-8)
        self.data = self.data.astype(np.float32)

        self.has_label = ldts is not None  # Check if labels are provided
        if self.has_label:
            self.ldts = np.ascontiguousarray(ldts)  # Nx3

        self.transform = transform
        self.channel_first = channel_first  # Flag for channel arrangement

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, ind):
        data = self.data[ind]  # LxC

        data = torch.from_numpy(data)  # torch
        if self.transform:
            data = self.transform(data)

        # Rearrange channels if channel_first is True
        if self.channel_first:
            data = data.transpose(1, 0)  # LxC -> CxL
            # data = data.transpose((1, 0))  # LxC -> CxL numpy

        if self.has_label:
            ldt = torch.from_numpy(self.ldts[ind]).long()  # 3 torch
            # ldt = self.ldts[ind]  # 3 numpy
            return data, ldt  # Return both data and label
        else:
            return data


class GpuBatches:
    """Keep a whole `BirdDataset` on the GPU and yield shuffled batches.

    A drop-in for `DataLoader` in the training loop, which only iterates its
    loader. It skips the per-sample `from_numpy`/transpose/collate work, and it
    lets the augmentation run once per batch on the GPU instead of once per
    sample on the CPU -- together worth roughly 10x an epoch on `starts.csv`.

    `transform` must be a batched transform (the `Batch*` classes in
    `data_augmentation`), since it receives a channel-first (N, C, T) batch.
    """

    def __init__(self, dataset, device, batch_size=None, transform=None):
        data = torch.from_numpy(dataset.data).to(device)  # N x T x C, normalized
        self.data = data.transpose(1, 2).contiguous()  # -> N x C x T
        self.ldts = torch.from_numpy(dataset.ldts).long().to(device)
        self.batch_size = len(dataset) if batch_size is None else batch_size
        self.transform = transform

    def __len__(self):
        return (self.data.shape[0] + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        indices = torch.randperm(self.data.shape[0], device=self.data.device)
        for start in range(0, len(indices), self.batch_size):
            selected = indices[start : start + self.batch_size]
            data = self.data[selected]
            if self.transform is not None:
                data = self.transform(data)
            yield data, self.ldts[selected]


class BirdDatasetNoNorm(Dataset):
    def __init__(
        self,
        all_measurements: np.ndarray,  # NxLxC
        ldts: np.ndarray = None,  # Nx3
        transform=None,
        channel_first=True,
    ):
        """
        dtype: all_measurements np.float32
        dtype: ldts np.int64 or None (if no labels are provided)
        :param channel_first: If True, data is returned in CxL format (channel-first). Otherwise, LxC (channel-last).
        """
        # data: NxLxC C=4
        self.data = np.ascontiguousarray(all_measurements, dtype=np.float32)

        self.has_label = ldts is not None  # Check if labels are provided
        if self.has_label:
            self.ldts = np.ascontiguousarray(ldts, dtype=np.int64)  # Nx3

        self.transform = transform
        self.channel_first = channel_first  # Flag for channel arrangement

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, ind):
        data = self.data[ind]  # LxC

        data = torch.from_numpy(data)  # torch
        if self.transform:
            data = self.transform(data)

        # Rearrange channels if channel_first is True
        if self.channel_first:
            data = data.transpose(1, 0)  # LxC -> CxL

        if self.has_label:
            ldt = torch.from_numpy(self.ldts[ind])  # 3 torch
            # ldt = self.ldts[ind]  # 3 numpy
            return data, ldt  # Return both data and label
        else:
            return data


# for new data
def read_csv_bird_file(data_file: Path):
    ids = []
    inds = []
    gps_imus = []
    labels = []
    confs = []
    with open(data_file, "r") as rfile:
        for row in rfile:
            items = row.split("\n")[0].split(",")
            id_ = int(items[0])
            ind = int(items[2])
            imu_x = float(items[3])
            imu_y = float(items[4])
            imu_z = float(items[5])
            gps_speed = float(items[6])
            item_last = items[7].split()
            label = int(item_last[0])
            conf = int(item_last[1])
            ids.append(id_)
            inds.append(ind)
            labels.append(label)
            confs.append(conf)
            gps_imus.append([imu_x, imu_y, imu_z, gps_speed])
    return ids, inds, gps_imus, labels, confs


def stats_per_csv_file(data_file, plot=False):
    ids, dinds, gps_imus, labels, confs = read_csv_bird_file(data_file)
    if plot:
        agps_imus = np.array(gps_imus, dtype=np.float32)
        _, axs = plt.subplots(4, 1, sharex=True)
        axs[0].plot(inds)
        axs[1].plot(labels)
        axs[2].plot(confs)
        axs[3].plot(
            agps_imus[:, 0], "r-*", agps_imus[:, 1], "b-*", agps_imus[:, 2], "g-*"
        )
        plt.show(block=False)
    total_data = len(labels)

    # remove zero conf and zero labels
    lcs = np.stack((labels, confs)).T
    inds = np.where((lcs[:, 0] != 0) & (lcs[:, 1] == 1))[0]

    labels = [labels[ind] for ind in inds]
    dinds = [dinds[ind] for ind in inds]
    ids = [ids[ind] for ind in inds]

    # # try to identify locations where indices are not divided by 20
    # lds = np.stack((labels, dinds)).T
    # inds = np.where(np.diff(dinds)!=1)[0] + 1

    num_labels = len(labels)
    num_data_points = num_labels / 20
    hist = list(np.histogram(labels, bins=range(1, 12))[0])
    print(data_file.stem)
    print(
        f"total: {total_data:6d}, # labels: {num_labels:6d}, # data: {num_data_points}"
    )
    print(dict(zip(range(0, 11), hist)))
    return hist, num_data_points


def combine_jsons_to_one_json(json_files, save_file):
    # input list[Path]
    combined_data = []
    for file_name in json_files:
        with open(file_name, "r") as file:
            data = json.load(file)
            combined_data.extend(data)
    with open(save_file, "w") as combined_file:
        json.dump(combined_data, combined_file)


def load_all_data_from_json(json_file):
    """
    Parameters
    ----------
    json_file: Path
        json file

    Returns
    -------
    tuple of np.ndarray
        first: N x 20 x 4, float64
        second: N x 3, int64
    """
    _, label_ids, device_ids, time_stamps, all_measurements = read_json_data(json_file)
    label_device_times = np.stack((label_ids, device_ids, time_stamps)).T
    return all_measurements.astype(np.float64), label_device_times.astype(np.int64)


def query_database_improved(database_url, sql_query, retries=5, delay=5):
    """
    Execute a SQL query and return the results with retry logic.

    This was due to this error message:
    Error processing device 298, date 2010-06-30 10:27:01: canceling statement due to conflict with recovery
    DETAIL:  User query might have needed to see row versions that must be removed.

    options: Passes PostgreSQL session parameters at connection time.
    - statement_timeout=60000  Cancels any SQL statement that runs longer than 60 seconds.
    - lock_timeout=5000  Cancels queries waiting more than 5 seconds to acquire a lock.
    - idle_in_transaction_session_timeout=60000  Terminates a session left idle inside a transaction for more than 60 seconds.
    """
    for attempt in range(retries):
        try:
            # Add Postgres timeouts (so a single slow query can’t hang a worker)
            connection = psycopg2.connect(
                database_url,
                options="-c statement_timeout=60000 -c lock_timeout=5000 -c idle_in_transaction_session_timeout=60000",
            )
            cursor = connection.cursor()
            cursor.execute(sql_query)
            result = cursor.fetchall()
            cursor.close()
            connection.close()
            return result
        except (psycopg2.OperationalError, psycopg2.errors.QueryCanceled) as e:
            if "canceling statement due to conflict with recovery" in str(e):
                if attempt < retries - 1:
                    print(
                        f"Query conflict with recovery, retrying in {delay} seconds..."
                    )
                    time.sleep(delay)
                else:
                    print(
                        "Max retries reached. Could not execute query due to recovery conflict."
                    )
                    raise
            else:
                raise


def query_database(database_url, sql_query):
    '''
    Execute a SQL query and return the results.

    format of database url:
    database_url = f"postgresql://{username}:{password}@{host}:{port}/{database_name}"

    # example queries
    device_id = 805
    start_time = '2015-05-27 09:19:34'
    end_time = '2015-05-27 09:20:34'

    # Get calibration imu values from database
    sql_query = f"""
    select *
    from gps.ee_tracker_limited
    where device_info_serial = {device_id}
    """

    # speed_2d for gpd speed
    sql_query = f"""
    SELECT *
    FROM gps.ee_tracking_speed_limited
    WHERE device_info_serial = {device_id} and date_time between '{start_time}' and '{end_time}'
    order by date_time
    """

    # get imu
    sql_query = f"""
    SELECT *
    FROM gps.ee_acceleration_limited
    WHERE device_info_serial = {device_id} and date_time between '{start_time}' and '{end_time}'
    order by date_time, index

    >>> results = query_database(database_url, sql_query)

    options: Passes PostgreSQL session parameters at connection time.
    - statement_timeout=60000  Cancels any SQL statement that runs longer than 60 seconds.
    - lock_timeout=5000  Cancels queries waiting more than 5 seconds to acquire a lock.
    - idle_in_transaction_session_timeout=60000  Terminates a session left idle inside a transaction for more than 60 seconds.
    """
    '''
    # connection = psycopg2.connect(dbname=database_name, user=username, password=password, host=host, port=port)
    # Add Postgres timeouts (so a single slow query can’t hang a worker)
    connection = psycopg2.connect(
        database_url,
        options="-c statement_timeout=60000 -c lock_timeout=5000 -c idle_in_transaction_session_timeout=60000",
    )
    cursor = connection.cursor()
    cursor.execute(sql_query)
    result = cursor.fetchall()
    cursor.close()
    connection.close()
    return result


def fetch_calibration_data(database_url, device_id):
    """
    Fetch calibration IMU values from the database.

    Returns
    -------
    list[float] or None
        Calibration values: [x_o, x_s, y_o, y_s, z_o, z_s].
        example: [124.8, 1275.7, 25.6, 1335.7, -14.1, 1331.9]
        None if the device has no row, or a value is missing or NaN.
    """
    sql_query = f"""
    SELECT *
    FROM gps.ee_tracker_limited
    WHERE device_info_serial = {device_id}
    """
    results = query_database_improved(database_url, sql_query)
    if len(results) == 0 or any(cell is None for cell in results[0][5:11]):
        return None
    values = [float(cell) for cell in results[0][5:11]]
    if not np.isfinite(values).all():
        return None
    return values


def fetch_gps_data(database_url, device_id, start_time, end_time):
    """
    Fetch GPS data from the database.
    `date_time, speed_2d, latitude, longitude, altitude, temperature

    Returns
    -------
    list[list]
        Each list contains [timestamp (int), speed_2d, latitude, longitude, altitude, temperature].
        example: [[1277920912, 0.053851636230134343, 53.0082892, 4.7180608, 5, None], ...]
    """
    sql_query = f"""
    SELECT *
    FROM gps.ee_tracking_speed_limited
    WHERE device_info_serial = {device_id} AND date_time BETWEEN '{start_time}' AND '{end_time}'
    ORDER BY date_time
    """
    results = query_database_improved(database_url, sql_query)
    if len(results) == 0:
        raise ValueError("No GPS data found")

    return [
        [
            int(result[1].replace(tzinfo=timezone.utc).timestamp()),
            result[-4],
            result[2],
            result[3],
            result[4],
            result[6],
        ]
        for result in results
        if result[-4] is not None
    ]


def fetch_imu_data(database_url, device_id, start_time, end_time):
    """
    Fetch IMU data from the database.

    Returns
    -------
    list[tuple]
        Each tuple contains IMU data for a specific timestamp and index.
        example: [(311, datetime.datetime(2010, 6, 30, 18, 1, 52), 0, 35, 92, 1317), ...]
    """
    sql_query = f"""
    SELECT *
    FROM gps.ee_acceleration_limited
    WHERE device_info_serial = {device_id} AND date_time BETWEEN '{start_time}' AND '{end_time}'
    ORDER BY date_time, index
    """
    results = query_database_improved(database_url, sql_query)
    if len(results) == 0:
        raise ValueError("No IMU data found")

    return [result for result in results if not is_none(*result[-3:])]


def raw2meas(x_m, y_m, z_m, x_o, x_s, y_o, y_s, z_o, z_s):
    """
    Convert raw IMU measurements (x_m, y_m, z_m) to calibrated values using calibration
    values (x_o, x_s, y_o, y_s, z_o, z_s). All values are floats.
    """
    x_a = (x_m - x_o) / x_s
    y_a = (y_m - y_o) / y_s
    z_a = (z_m - z_o) / z_s
    return x_a, y_a, z_a


def is_none(x, y, z):
    """
    Check if any of the values are None.
    """
    return x is None or y is None or z is None


def identify_and_process_groups(data, glen=20):
    """
    Identify and process groups of items with consecutive indices.

    Parameters
    ----------
    data : list of list
        A list of items, where each item is a list containing an index and additional values.
        The indices are expected to be in a sorted and potentially grouped sequential order.
    glen : int
        Group length. Default is 20.

    Returns
    -------
    list of list
        A list containing subgroups of the input items. Each subgroup is a list of exactly
        20 items from the original list, based on consecutive indices, and only subgroups that
        could be fully formed (i.e., with exactly 20 elements) are included.

    Examples
    --------
    >>> data = [[1, 'a'], [2, 'b'], ..., [46, 'x'], [1, 'y'], ..., [60, 'aa']]
    >>> identify_and_process_groups(data)
    [[[1, 'a'], [2, 'b'], ..., [20, 't']], [[21, 'u'], [22, 'v'], ..., [40, 'dd']]]
    """
    indices = [item[0] for item in data]
    groups = []
    current_group = [(indices[0], 0)]  # Store index along with its position

    for i in range(1, len(indices)):
        if indices[i] == current_group[-1][0] + 1:
            current_group.append((indices[i], i))
        else:
            groups.append(current_group)
            current_group = [(indices[i], i)]

    groups.append(current_group)
    filtered_groups = [group for group in groups if len(group) >= glen]

    final_groups = []
    for group in filtered_groups:
        for i in range(0, len(group), glen):
            subgroup_tuples = group[i : i + glen]
            if len(subgroup_tuples) == glen:
                subgroup = [data[t[1]] for t in subgroup_tuples]
                final_groups.append(subgroup)

    return final_groups


def match_gps_to_groups(groups, times_gps_infos):
    """
    Match GPS data to IMU groups and filter out unmatched groups.

    Parameters
    ----------
    groups : list of list
        The IMU data groups.
    times_gps_infos : list of list
        The GPS data including timestamp, GPS speed, latitude, longitude, altitude, and temperature.

    Returns
    -------
    list of list
        The matched IMU data groups with GPS data.

    Raises
    ------
    ValueError
        If a group has different timestamps.
    """
    # Filter out groups without corresponding gps information
    filtered_groups = []
    for group in groups:
        timestamps = {i[1] for i in group}
        if len(timestamps) != 1:
            raise ValueError("Different timestamps for a group")
        timestamp = timestamps.pop()
        gps = [gt[1:] for gt in times_gps_infos if gt[0] == timestamp]
        if gps:
            filtered_groups.append((group, gps[0]))

    # Extend the items in the remaining groups
    for group, gps in filtered_groups:
        for item in group:
            item.extend(gps)

    # Replace original groups with the filtered and processed ones
    return [group for group, _ in filtered_groups]


def format_sensor_data(groups, device_id):
    """
    Process the data groups into the final format.

    Parameters
    ----------
    groups : list of list
        The matched IMU and GPS data groups.
    device_id : int
        The unique identifier of the device.

    Returns
    -------
    tuple of np.ndarray
        The first np.ndarray is a 2D array containing IMU data (x, y, z) and GPS 2D speed.
        The second np.ndarray consists of indices, device IDs, and timestamps.
        The third np.ndarray consists of latitude, longitude, altitude, temperature.
    """
    igs = []  # IMU and GPS
    idts = []  # Index, device_id, timestamp
    llat = []  # Latitude, longitude, altitude, temperature

    for group in groups:
        for item in group:
            igs.append(item[2:6])
            index, timestamp = item[0], item[1]
            idts.append([index, device_id, timestamp])
            llat.append(item[6:])

    return np.array(igs), np.array(idts, dtype=np.int64), llat


def calibrate_imu_data(imu_data, calibration_values):
    """
    Calibrate IMU data using the provided calibration values.

    Parameters
    ----------
    imu_data : list[tuple]
        Raw IMU data. e.g. (311, datetime.datetime(2010, 6, 30, 18, 1, 52), 0, 35, 92, 1317)
    calibration_values : list[float]
        Calibration values for the IMU data. e.g. [124.8, 1275.7, 25.6, 1335.7, -14.1, 1331.9]

    Returns
    -------
    list[list]
        Calibrated IMU data.
        e.g. [[0, 1277920912, -0.07039273, 0.04971176, 0.99939935], ...]
    """
    # indices are zero-based
    indices = [result[2] for result in imu_data]
    if indices[0] == 1:  #
        indices = [ind - 1 for ind in indices]
    timestamps = [
        int(result[1].replace(tzinfo=timezone.utc).timestamp()) for result in imu_data
    ]
    imus = [
        np.round(raw2meas(*result[-3:], *calibration_values), 8) for result in imu_data
    ]
    data = [[i, t, *imu] for i, t, imu in zip(indices, timestamps, imus)]
    return data


# Accelerometer calibration estimated from the data. Translated from the R
# functions of Eldar Rakhimberdiev (calibration_functions.R, ver 0.1, 17.02.2026).
# For a device without calibration values, e.g. Ornitela. Each axis goes to g as
# acc_g = (raw - b) / s, with b and s chosen so that the magnitude is 1 g while
# the tag is static.
# ============================================================================

ORNITELA_ACC_SCALE = 1058.8  # mean raw-to-g scale of 5 Ornitela tags (sd 11.9)


def detect_static(x, y, z, fs=None, win_sec=2, win=None, q_static=0.10):
    """
    Find the moments the tag is static.

    The standard deviation of the magnitude, and of its jerk, is taken over a
    window centred on each sample. A sample is static when both are at or below
    their q_static quantile.

    Parameters
    ----------
    x, y, z : np.ndarray
        Raw accelerations, one value per sample.
    fs : float
        Sampling rate in Hz. The window is round(fs * win_sec) samples.
    win_sec : float
        Window length in seconds.
    win : int
        Window length in samples, used instead of fs and win_sec.
    q_static : float
        The fraction of the samples expected to be static.

    Returns
    -------
    np.ndarray of bool
        True for a static sample.
    """
    if win is None:
        if fs is None or not np.isfinite(fs) or fs <= 0:
            raise ValueError(
                "Provide either fs (sampling rate, Hz) or win (window length in samples)."
            )
        win = max(5, int(np.round(fs * win_sec)))
    else:
        win = max(5, int(win))

    m = np.sqrt(x**2 + y**2 + z**2)
    jerk = np.concatenate([[np.nan], np.abs(np.diff(m))])

    # Centred as in R zoo::rollapply: an even window has one more sample after
    # the centre than before it. NaN where the window does not fit.
    sd_m = pd.Series(m).rolling(win).std().shift(-(win // 2)).to_numpy()
    sd_j = pd.Series(jerk).rolling(win).std().shift(-(win // 2)).to_numpy()

    is_static = np.zeros(len(m), dtype=bool)
    if np.isfinite(sd_m).any() and np.isfinite(sd_j).any():
        thr_m = np.nanquantile(sd_m, q_static)
        thr_j = np.nanquantile(sd_j, q_static)
        is_static = (sd_m <= thr_m) & (sd_j <= thr_j)  # NaN compares False
    return is_static


def orientation_coverage(x, y, z):
    """
    How many postures the static samples cover.

    The score is the smallest eigenvalue of the covariance of the unit
    acceleration vectors. Near 0, the samples are mostly one posture, and the
    offsets b cannot be told apart from the scales s.

    Returns
    -------
    tuple
        The score, and the three eigenvalues from large to small. The score is 0
        for fewer than 100 samples.
    """
    m = np.sqrt(x**2 + y**2 + z**2)
    ok = np.isfinite(m) & (m > 0)
    if ok.sum() < 100:
        return 0.0, np.full(3, np.nan)

    u = np.stack([x[ok], y[ok], z[ok]], axis=1) / m[ok, None]
    eig = np.sort(np.linalg.eigvalsh(np.cov(u, rowvar=False)))[::-1]
    return eig[2], eig


def fit_scale_only(x, y, z):
    """
    One scale for all axes and no offset: the median magnitude.
    """
    m = np.sqrt(x**2 + y**2 + z**2)
    m = m[np.isfinite(m)]
    s = np.median(m) if len(m) > 0 else np.nan
    return dict(
        method="scale_only",
        bx=0.0,
        by=0.0,
        bz=0.0,
        sx=s,
        sy=s,
        sz=s,
        converged=True,
        msg="ok",
    )


def fit_diag_offset_bounded(
    x, y, z, S0=None, scale_mult=(0.5, 2.0), bias_mult=0.5, lambda_s=10, lambda_b=1
):
    """
    An offset b and a scale s per axis, so that the static magnitude is near 1 g.

    The loss is a Huber loss on (magnitude - 1), plus two penalties: one keeps
    each scale near S0 (on a log scale), the other keeps each offset small
    relative to S0. Bounds: s in S0 * scale_mult, |b| <= bias_mult * S0.

    Parameters
    ----------
    x, y, z : np.ndarray
        Raw accelerations of the static samples.
    S0 : float
        Scale to stay near. Default: the median static magnitude.

    Returns
    -------
    dict or None
        bx, by, bz, sx, sy, sz, and the optimizer outcome. None if S0 is not a
        positive number.
    """
    if S0 is None:
        m = np.sqrt(x**2 + y**2 + z**2)
        S0 = np.median(m[np.isfinite(m)])
    if not np.isfinite(S0) or S0 <= 0:
        return None

    xyz = np.stack([x, y, z], axis=1)
    k = 0.02  # Huber threshold, in g

    # theta = (bx, by, bz, log sx, log sy, log sz)
    def objective(theta):
        b, log_s = theta[:3], theta[3:]
        g = (xyz - b) / np.exp(log_s)
        mg = np.sqrt((g**2).sum(axis=1))
        r = mg - 1
        a = np.abs(r)
        loss = np.where(a <= k, 0.5 * r**2, k * (a - 0.5 * k)).sum()
        loss += lambda_s * ((log_s - np.log(S0)) ** 2).sum()
        loss += lambda_b * ((b / S0) ** 2).sum()
        return loss

    b_lim = bias_mult * S0
    lo = [-b_lim] * 3 + [np.log(S0 * scale_mult[0])] * 3
    hi = [b_lim] * 3 + [np.log(S0 * scale_mult[1])] * 3

    # Start: the median of each axis, projected onto the bounds as R optim does
    theta0 = np.concatenate([np.median(xyz, axis=0), [np.log(S0)] * 3])
    theta0 = np.clip(theta0, lo, hi)

    # R optim L-BFGS-B defaults: lmm=5, factr=1e7 (ftol here), pgtol=0.
    # Derivatives are numerical, as in R.
    opt = minimize(
        objective,
        theta0,
        method="L-BFGS-B",
        bounds=list(zip(lo, hi)),
        options=dict(maxiter=2500, maxcor=5, ftol=1e7 * np.finfo(float).eps, gtol=0),
    )
    return dict(
        method="diag_offset",
        converged=bool(opt.success),
        value=opt.fun,
        bx=opt.x[0],
        by=opt.x[1],
        bz=opt.x[2],
        sx=np.exp(opt.x[3]),
        sy=np.exp(opt.x[4]),
        sz=np.exp(opt.x[5]),
        msg=opt.message,
    )


def acc_apply(x, y, z, params=None):
    """
    Convert raw accelerations to g with calibration parameters.

    Parameters
    ----------
    x, y, z : np.ndarray
        Raw accelerations.
    params : dict
        bx, by, bz, sx, sy, sz. If None, no offset and ORNITELA_ACC_SCALE.

    Returns
    -------
    np.ndarray
        N x 4: x_g, y_g, z_g and the magnitude m_g.
    """
    if params is None:
        params = dict(bx=0, by=0, bz=0, sx=ORNITELA_ACC_SCALE)
        params["sy"] = params["sz"] = ORNITELA_ACC_SCALE
        warnings.warn(
            f"No calibration parameters provided. Using {ORNITELA_ACC_SCALE} default."
        )
    p = params
    xyz_g = raw2meas(x, y, z, p["bx"], p["sx"], p["by"], p["sy"], p["bz"], p["sz"])
    xyz_g = np.stack(xyz_g, axis=1)
    return np.column_stack([xyz_g, np.sqrt((xyz_g**2).sum(axis=1))])


def acc_calibrate(
    x,
    y,
    z,
    fs=None,
    win_sec=2,
    win=None,
    q_static=0.10,
    method="auto",
    min_static=300,
    coverage_min=0.02,
    scale_mult=(0.5, 2.0),
    bias_mult=0.5,
    lambda_s=10,
    lambda_b=1,
):
    """
    Estimate the calibration of one device from its raw accelerations.

    The data must hold moments where the tag is static, even on the animal.

    Parameters
    ----------
    x, y, z : np.ndarray
        Raw accelerations of one device, in time order.
    fs, win_sec, win, q_static
        Static detection, see `detect_static`. The R example uses fs=20 and
        q_static=0.85, for a tag that hardly moved.
    method : str
        - "scale_only": one scale for all axes, no offset.
        - "diag_offset": an offset and a scale per axis.
        - "auto": the same as "diag_offset". Both fall back to "scale_only"
          when the static samples cover too few postures (coverage_min).
        Any method falls back to "scale_only" with fewer than min_static static
        samples, or when the optimizer fails.
    scale_mult, bias_mult, lambda_s, lambda_b
        Bounds and penalties, see `fit_diag_offset_bounded`.

    Returns
    -------
    dict
        - params: bx, by, bz, sx, sy, sz and the method used.
        - diagnostics: number of static samples, their median raw magnitude,
          orientation coverage, and the median and IQR (interquartile range)
          of their calibrated magnitude.
        - data: N x 4 calibrated x_g, y_g, z_g, m_g.
        - is_static: N booleans.

    Examples
    --------
    >>> res = acc_calibrate(acc_x, acc_y, acc_z, fs=20, q_static=0.85)
    >>> res["params"]["sx"]
    """
    if method not in ("auto", "scale_only", "diag_offset"):
        raise ValueError(f"Unknown method: {method}")
    x, y, z = (np.asarray(v, dtype=np.float64) for v in (x, y, z))

    is_static = detect_static(
        x, y, z, fs=fs, win_sec=win_sec, win=win, q_static=q_static
    )
    st = is_static & np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    xs, ys, zs = x[st], y[st], z[st]
    n_static = int(st.sum())

    score, eig = orientation_coverage(xs, ys, zs)
    S0 = np.median(np.sqrt(xs**2 + ys**2 + zs**2)) if n_static > 0 else np.nan

    if method == "scale_only" or n_static < min_static:
        p = fit_scale_only(xs, ys, zs)
        if n_static < min_static:
            p["method"] = f"scale_only (fallback: n_static<{min_static})"
    elif not np.isfinite(score) or score < coverage_min:
        p = fit_scale_only(xs, ys, zs)
        reason = "auto" if method == "auto" else "fallback"
        p["method"] = (
            f"scale_only ({reason}: low orientation coverage={round(score, 4)})"
        )
    else:
        p = fit_diag_offset_bounded(
            xs,
            ys,
            zs,
            S0=S0,
            scale_mult=scale_mult,
            bias_mult=bias_mult,
            lambda_s=lambda_s,
            lambda_b=lambda_b,
        )
        if p is None or not p["converged"]:
            p = fit_scale_only(xs, ys, zs)
            p["method"] = "scale_only (fallback: optimizer)"

    data = acc_apply(x, y, z, p)
    mg_st = data[is_static, 3]
    mg_st = mg_st[np.isfinite(mg_st)]
    has_mg = len(mg_st) > 0
    diagnostics = dict(
        n_static=n_static,
        S0_static_median=S0,
        orientation_coverage=score,
        eig1=eig[0],
        eig2=eig[1],
        eig3=eig[2],
        median_mg_static=np.median(mg_st) if has_mg else np.nan,
        iqr_mg_static=(
            np.subtract(*np.percentile(mg_st, [75, 25])) if has_mg else np.nan
        ),
    )
    return dict(params=p, diagnostics=diagnostics, data=data, is_static=is_static)


def estimate_calibration(imu_data, fs=20, q_static=0.85, min_static=300):
    """
    Estimate calibration values from raw IMU data, for a device without them.

    Uses `acc_calibrate` with method "auto". With fewer than min_static static
    samples, it uses no offset and ORNITELA_ACC_SCALE instead. A scale fitted on
    a few bursts would set their own magnitude to 1 g, even in flight.

    Parameters
    ----------
    imu_data : list[tuple]
        Raw IMU data, as from `fetch_imu_data`. x, y, z are the last three.
    fs : float
        Sampling rate in Hz.
    q_static : float
        The fraction of the samples expected to be static. 0.85 is the value of
        the R example, and gives the calibration of `all_devices_calibrated.csv`.
    min_static : int
        Fewest static samples to trust the estimate.

    Returns
    -------
    list[float]
        Calibration values: [x_o, x_s, y_o, y_s, z_o, z_s], as
        `fetch_calibration_data`.
    """
    x, y, z = np.array([result[-3:] for result in imu_data], dtype=np.float64).T
    res = acc_calibrate(x, y, z, fs=fs, q_static=q_static, min_static=min_static)
    n_static = res["diagnostics"]["n_static"]
    if n_static < min_static:
        warnings.warn(
            f"{n_static} static samples, fewer than {min_static}. "
            f"Using {ORNITELA_ACC_SCALE} default calibration."
        )
        return [0.0, ORNITELA_ACC_SCALE] * 3
    p = res["params"]
    return [p["bx"], p["sx"], p["by"], p["sy"], p["bz"], p["sz"]]


def combine_sensor_data(calibrated_imu_data, gps_data, device_id, glen):
    groups = identify_and_process_groups(calibrated_imu_data, glen)

    matched_groups = match_gps_to_groups(groups, gps_data)
    if len(matched_groups) == 0:
        raise ValueError("No matching IMU and GPS data found")

    return format_sensor_data(matched_groups, device_id)


def get_data(database_url, device_id, start_time, end_time, glen=20):
    """
    Retrieve sensor data from a specified database within a given time range.

    Parameters
    ----------
    database_url : str
        The URL of the database to query.
        Example: "postgresql://username:password@host:port/database_name".
    device_id : int
        The unique identifier of the device whose data is being queried.
    start_time : str
        The start of the time range for data retrieval, formatted as '%Y-%m-%d %H:%M:%S'.
        Example: '2012-05-27 03:50:46'.
    end_time : str
        The end of the time range for data retrieval, formatted as '%Y-%m-%d %H:%M:%S'.
        Note: `start_time` and `end_time` can be the same.
    glen : int
        Group length. Default is 20.

    Returns
    -------
    tuple of np.ndarray
        The first np.ndarray is a 2D array containing IMU data (x, y, z) and GPS 2D speed.
        The second np.ndarray consists of indices, device IDs, and timestamps.
        The third np.ndarray consists of latitude, longitude, altitude, temperature.
        igs, idts 2D array: Nx20 x 4, Nx20 x 3, llat: list Nx20 x 4

    Examples
    --------
    >>> database_url = "postgresql://username:password@host:port/database_name"
    >>> database_url = "postgresql://username:password@pub.e-ecology.nl:5432/eecology"
    >>> device_id = 541
    >>> start_time = '2012-05-17 00:00:59'
    >>> gimus, idts, llat = get_data(database_url, device_id, start_time, start_time)
    >>> gimus[40]
    array([0.07432701, -0.13902547,  0.96671783,  1.26196257])
    >>> idts[40]
    array([40, 541, 1337212859])
    >>> llat[40]
    [52.6001054, 4.3212097, -1, 30.5]

    Notes
    -----
    The function queries a database to retrieve calibration IMU values, 2D GPS speed,
    and IMU data for a specific device within a given time range. It processes this
    data and returns it in two structured numpy array format.

    A device without calibration values is calibrated from its IMU data in this
    time range (`estimate_calibration`). A longer range gives a better estimate.
    """
    calibration_values = fetch_calibration_data(database_url, device_id)
    gps_data = fetch_gps_data(database_url, device_id, start_time, end_time)
    imu_data = fetch_imu_data(database_url, device_id, start_time, end_time)

    if calibration_values is None:
        calibration_values = estimate_calibration(imu_data)
    cal_imu_data = calibrate_imu_data(imu_data, calibration_values)

    return combine_sensor_data(cal_imu_data, gps_data, device_id, glen)


def random_time_between(start_time_str, end_time_str, time_format="%Y-%m-%d %H:%M:%S"):
    """
    Generate a random time between two given times.

    Parameters:
    start_time_str (str): The start time as a string.
    end_time_str (str): The end time as a string.
    time_format (str): The format of the time strings.

    Returns:
    datetime: A random datetime between the start and end times.

    Example:
    >>> start = '2012-05-17 00:00:59'
    >>> end = '2012-05-18 00:00:59'
    """
    # Convert the time strings to datetime objects
    start_time = datetime.strptime(start_time_str, time_format)
    end_time = datetime.strptime(end_time_str, time_format)

    # Calculate the difference between the two times
    time_diff = end_time - start_time

    # Generate a random number of seconds between 0 and the total difference in seconds
    random_seconds = np.random.randint(0, int(time_diff.total_seconds()))

    # Add the random number of seconds to the start time to get a random time
    random_time = start_time + timedelta(seconds=random_seconds)

    return random_time


def generate_random_time_intervals(
    start_time_str,
    end_time_str,
    n_times,
    interval_minutes=15,
    time_format="%Y-%m-%d %H:%M:%S",
):
    """
    Generate multiple random times intervals between two given times.

    Parameters:
    start_time_str (str): The start time as a string.
    end_time_str (str): The end time as a string.
    n_times (int): The number of random times to generate.
    interval_minutes (int): The interval in minutes for the next time after each random time.
    time_format (str): The format of the time strings.

    Returns:
    list of tuples: Each tuple contains a random datetime and the datetime 15 minutes later.

    Example usage:
    start = '2012-01-01 00:00:00'
    end = '2013-01-01 00:00:00'
    n_times = 10  # Generate 10 random times
    random_times = generate_random_time_intervals(start, end, n_times)

    for random_time, interval_time in random_times:
        print(f"Random time: {random_time}, 15 minutes later: {interval_time}")
    """
    # Convert the time strings to datetime objects
    start_time = datetime.strptime(start_time_str, time_format)
    end_time = datetime.strptime(end_time_str, time_format)

    # Calculate the difference between the two times
    time_diff = end_time - start_time

    # Generate n random times in seconds between the start and end times
    random_seconds = np.random.randint(0, int(time_diff.total_seconds()), n_times)

    random_times = [
        start_time + timedelta(seconds=int(seconds)) for seconds in random_seconds
    ]
    interval = timedelta(minutes=interval_minutes)

    # Create list of tuples with random time and the time 15 minutes later
    random_times_with_intervals = [(time, time + interval) for time in random_times]

    return random_times_with_intervals


def append_to_csv(save_file, gimus, idts):
    items = []
    timestamp = idts[0, 2]
    label = -1  # no label
    device_id = idts[0, 1]
    ftime = datetime.fromtimestamp(timestamp, tz=timezone.utc).strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    for idt, gimu in zip(idts, gimus):
        index = idt[0]
        item = (
            f"{device_id},{ftime},{index},{label},{gimu[0]:.8f},{gimu[1]:.8f},"
            f"{gimu[2]:.8f},{gimu[3]:.8f}\n"
        )
        items.append(item)

    with open(save_file, "a") as rfile:
        for item in items:
            rfile.write(item)


def save_specific_labels(data_file, save_file, keep_labels):
    """
    Keeping only specified classes

    data_file: str, Path
        e.g. "/home/fatemeh/Downloads/bird/data/final/corrected_combined_unique_sorted012.csv"
    save_file: str, Path
        e.g. "/home/fatemeh/Downloads/bird/data/final/balanced.csv"
    keep_labels : list of int
        List of class labels to retain in the dataset.
        Example: [0, 2, 4, 5, 6, 9]  # removed: [1, 3, 7, 8]

    Replace: get_specific_labesl and similar but not completely to load_csv_pandas
    """

    df = pd.read_csv(data_file, header=None)
    df = pd.concat([df[df[3] == i] for i in keep_labels])
    df = df.reset_index(drop=True)
    # for i, j in enumerate(keep_labels):
    #     df.loc[df[3] == j, 3] = i
    df.to_csv(save_file, index=False, header=None, float_format="%.6f")


def load_csv_pandas(data_file, labels_to_use, glen=20):
    """
    data_file: e.g. row: 757,2014-05-18 06:58:26,20,0,-0.09648467,-0.04426107,0.45049885,8.89139205
    e.g. labels_to_use = [0, 4, 5, 6]

    Replace:
    igs, ldts = bd.load_csv(data_file)
    igs, ldts = bd.get_specific_labesl(igs, ldts, labels_to_use)
    """

    df = pd.read_csv(data_file, header=None)
    # GPS 2D speed smaller than 30 m/s
    df = df[df[7] < 30.0].copy()
    # Clip IMU x, y, z values between -2, 2
    df[[4, 5, 6]] = df[[4, 5, 6]].clip(-2.0, 2.0)
    df = df[df[3].isin(labels_to_use)].reset_index(drop=True)
    present = sorted(df[3].unique())
    df[3] = df[3].map({lab: i for i, lab in enumerate(present)})
    df["ts"] = (
        pd.to_datetime(df[1], format="%Y-%m-%d %H:%M:%S", utc=True).astype(
            "int64"
        )  # nanoseconds as int64
        // 1_000_000_000  # convert to seconds
    )
    igs = df[[4, 5, 6, 7]].values.reshape(-1, glen, 4)
    ldts = df[[3, 0, "ts", 2]].values.reshape(-1, glen, 4)
    return igs, ldts[:, 0, :]


def burst_keys(data_file, labels_to_use, glen=20):
    """One (device id, datetime text, start index) per segment, in load order.

    Reads the CSV exactly as `load_csv_pandas` does, so key i names segment i
    there. The timestamp `load_csv_pandas` returns cannot do this job: under
    pandas 3 it is 1000x too small (see docs/lesson_learned.md).

    Used to carry one run's split over to another data file, and to compare two
    files segment by segment.
    """
    df = pd.read_csv(data_file, header=None)
    df = df[df[7] < 30.0]
    df = df[df[3].isin(list(labels_to_use))].reset_index(drop=True)
    return [tuple(row) for row in df.iloc[::glen][[0, 1, 2]].itertuples(index=False)]


def load_csv(csv_file, g_len=20):
    """
    e.g. row: 757,2014-05-18 06:58:26,20,0,-0.09648467,-0.04426107,0.45049885,8.89139205

    Returns
    -------
    tuple of np.ndarray
        first: N x 20 x 4, float64
        second: N x 3, int64
    """
    igs = []
    ldts = []
    with open(csv_file, "r") as file:
        for row in file:
            items = row.strip().split(",")
            device_id = int(items[0])
            timestamp = (
                datetime.strptime(items[1], "%Y-%m-%d %H:%M:%S")
                .replace(tzinfo=timezone.utc)
                .timestamp()
            )
            label = int(items[3])
            ig = [float(i) for i in items[4:]]
            igs.append(ig)
            ldts.append([label, device_id, timestamp])
    igs = np.array(igs).astype(np.float64).reshape(-1, g_len, 4)
    ldts = np.array(ldts).astype(np.int64).reshape(-1, g_len, 3)[:, 0, :]
    return igs, ldts


def shuffle_data(gimus, idts):
    inds = np.arange(gimus.shape[0])
    np.random.shuffle(inds)
    gimus = gimus[inds]
    idts = idts[inds]
    return gimus.astype(np.float64), idts.astype(np.int64)


def reindex_ids(ldts):
    unique_ids = sorted(set(ldts[:, 0]))  # sorted added in commit: 11a07d5
    new_ldts = ldts.copy()
    for i, unique_id in enumerate(unique_ids):
        new_ldts[ldts[:, 0] == unique_id, 0] = i
    return new_ldts


def get_specific_labesl(all_measurements, ldts, labels_to_use):
    """
    e.g. labels_to_use=[0, 2, 4, 5]
    """
    agps_imus = np.empty(shape=(0, 20, 4))
    new_ldts = np.empty(shape=(0, 3), dtype=np.int64)
    for i in labels_to_use:
        agps_imus = np.concatenate(
            (agps_imus, all_measurements[ldts[:, 0] == i]), axis=0
        )
        new_ldts = np.concatenate((new_ldts, ldts[ldts[:, 0] == i]), axis=0)

    inds = np.arange(new_ldts.shape[0])
    np.random.shuffle(inds)
    agps_imus = agps_imus[inds]
    new_ldts = new_ldts[inds]
    new_ldts = reindex_ids(new_ldts)
    return agps_imus, new_ldts


def combine_specific_labesl(ldts, target_labels):
    """
    e.g. target_labels=[0, 2, 4, 5]
    """
    new_id = target_labels[0]
    new_ldts = ldts.copy()
    for i in target_labels:
        new_ldts[ldts[:, 0] == i] = new_id
    return new_ldts


def load_filter_shuffle(data_file, labels_to_use):
    """
    imugs: N x 20 x 4 or N x 4 x 20 (channel_first): (imu_x, imu_y, imu_z, gps_speed)
    ldts: N x 3: (label, device_id, timestamp)
    """
    imugs, ldts = load_csv(data_file)
    # ldts = bd.combine_specific_labesl(ldts, [2, 8])
    imugs, ldts = get_specific_labesl(imugs, ldts, labels_to_use)
    imugs, ldts = shuffle_data(imugs, ldts)
    # make data shorter
    # ldts = np.repeat(ldts, 2, axis=0)
    # imugs = imugs.reshape(-1, 10, 4)
    return imugs, ldts


def get_bird_dataset_from_csv(data_file, labels_to_use, channel_first=True):
    """
    Load and prepare data, return Dataset.
    imugs: N x 20 x 4 or N x 4 x 20 (channel_first): (imu_x, imu_y, imu_z, gps_speed)
    ldts: N x 3: (label, device_id, timestamp)
    """
    imugs, ldts = load_filter_shuffle(data_file, labels_to_use)
    dataset = BirdDataset(imugs, ldts, channel_first=channel_first)
    print(len(ldts), imugs.shape)
    return dataset


def prepare_train_valid_dataset(
    data_file, train_per, data_per, labels_to_use, channel_first=True, transforms=None
):
    """Load and prepare data, return train and eval Dataset."""
    imugs, ldts = load_filter_shuffle(data_file, labels_to_use)
    n_trainings = int(imugs.shape[0] * train_per * data_per)
    n_valid = int(imugs.shape[0] * (1 - train_per) * data_per)
    train_imugs = imugs[:n_trainings]
    valid_imugs = imugs[n_trainings : n_trainings + n_valid]
    train_ldts, valid_ldts = (
        ldts[:n_trainings],
        ldts[n_trainings : n_trainings + n_valid],
    )

    train_dataset = BirdDataset(train_imugs, train_ldts, transforms, channel_first)
    eval_dataset = BirdDataset(valid_imugs, valid_ldts, transforms, channel_first)

    print(
        len(train_ldts),
        len(valid_ldts),
        train_imugs.shape,
        valid_imugs.shape,
    )

    return train_dataset, eval_dataset


def load_gimu_data(cfg):
    gimus = []
    parquet_files = cfg.data_path.glob("*.parquet")
    for parquet_file in parquet_files:
        df = pd.read_parquet(parquet_file)
        data = np.vstack(df["gimu"].apply(lambda x: x.reshape(-1, 20, 4)))
        print(parquet_file.stem, data.shape)
        gimus.append(data)
    gimus = np.vstack(gimus)

    # free memory
    del df, data
    gc.collect()
    # df = pd.read_parquet(cfg.data_path)
    # gimus = np.vstack(df["gimu"].apply(lambda x: x.reshape(-1, 20, 4)))
    # gimus = read_csv_files(cfg.data_path)
    # gimus = gimus.reshape(-1, cfg.g_len, cfg.in_channel)
    gimus = np.ascontiguousarray(gimus)
    print(gimus.shape)
    return gimus


def prepare_dataloaders(dataset, cfg):
    # Calculate the sizes for training and validation datasets
    train_size = int(cfg.train_per * cfg.data_per * len(dataset))
    val_size = len(dataset) - train_size
    generator = torch.Generator().manual_seed(cfg.seed)  # for random_split
    train_dataset, eval_dataset = random_split(
        dataset, [train_size, val_size], generator=generator
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=min(cfg.batch_size, len(train_dataset)),
        shuffle=True,
        num_workers=cfg.num_workers,
        drop_last=False,
        pin_memory=True,  # fast but more memory
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=min(cfg.batch_size, len(eval_dataset)),
        shuffle=False,
        num_workers=cfg.num_workers,
        drop_last=False,
        pin_memory=True,
    )

    len_data, len_train, len_eval = len(dataset), len(train_dataset), len(eval_dataset)

    print(f"data shape: {train_dataset[0][0].shape}")  # 3x20
    print(f"all data: {len_data:,}, train: {len_train:,}, valid: {len_eval:,},  \
        train_loader: {len(train_loader)}, eval_loader: {len(eval_loader)}")
    return train_loader, eval_loader


def balance_data(data_file, save_file, keep_labels):
    """
    Balances the dataset by keeping only specified classes and downsampling
    the remaining classes to have an equal number of instances based on the smallest
    class size. The balanced dataset is then saved to a specified file.

    data_file: str, Path
        e.g. "/home/fatemeh/Downloads/bird/data/final/corrected_combined_unique_sorted012.csv"
    save_file: str, Path
        e.g. "/home/fatemeh/Downloads/bird/data/final/balanced.csv"
    keep_labels : list of int
        List of class labels to retain in the dataset.
        Example: [0, 2, 4, 5, 6, 9]  # removed: [1, 3, 7, 8]
    """
    df = pd.read_csv(data_file, header=None)
    # len_data = 364*20 # 7280 for keep_labels=[0, 2, 4, 5, 6, 9]
    len_data = min([len(df[df[3] == i]) for i in keep_labels])
    df = pd.concat([df[df[3] == i].iloc[:len_data] for i in keep_labels])
    df = df.reset_index(drop=True)
    df.to_csv(save_file, index=False, header=None, float_format="%.6f")
    # To get label names
    # from behavior import utils as bu
    # ind2keep = {i:j for i, j in enumerate(keep_labels)}
    # {i: bu.ind2name[j] for i, j in ind2keep.items()}
    # {0: 'Flap', 1: 'Soar', 2: 'Float', 3: 'SitStand', 4: 'TerLoco', 5: 'Pecking'}


def select_random_groups(df, n_samples, glen=20):
    sel_df = []
    inds = df.iloc[::glen].index.tolist()
    ii = np.random.choice(len(inds), n_samples, replace=False)
    sel_inds = [inds[i] for i in ii]
    for ind in sel_inds:
        # NB. loc is inclusive. df.loc[0:10] includes 10.
        sel_df.append(df.loc[ind : ind + glen - 1])
    return pd.concat(sel_df)


def create_balanced_data(df, keep_labels, n_samples=None, glen=20):
    """
    Creates a balanced dataset by sampling equal number of groups from each specified class.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe containing bird behavior data
    keep_labels : list of int
        List of class labels to retain in the dataset
        Example: [0, 2, 4, 5, 6, 9] for specific behaviors
    n_samples : int, optional
        Number of groups to sample per class. If None, uses size of smallest class
    glen : int, default=20
        Number of measurements per group

    Returns
    -------
    pd.DataFrame
        Balanced dataframe containing equal number of groups from each class

    Notes
    -----
    - Original data typically has unbalanced classes
    - Each group contains glen consecutive measurements
    - If n_samples=None, will use smallest class size divided by glen
    - Random sampling is used to select groups within each class
    """
    len_data = min([len(df[df[3] == i]) for i in keep_labels])
    if n_samples is None:
        n_samples = len_data // glen
        print(f"n_samples: {n_samples}")

    sel_df = []
    for i in keep_labels:
        label_df = df[df[3] == i].copy()
        sel_df.append(select_random_groups(label_df, n_samples, glen))
    sel_df = pd.concat(sel_df).reset_index(drop=True)
    return sel_df
    # sel_df.to_csv(save_file, index=False, header=None, float_format="%.6f")


def moment_bird_collate_fn(batch, seq_len=32):
    """
    batch: list of (data, label) tuples where
      data is Tensor shaped (C, g_len)
      label is Tensor shaped (…)
    returns:
      x_flat:    Tensor of shape (B, C, seq_len)
      mask_flat: Tensor of shape (B, seq_len)
      y_batch:   Tensor of shape (B, …)
    """
    # unpack
    has_label = len(batch[0]) == 2
    if has_label:
        xs, ys = zip(*batch)
    else:
        xs = batch

    # Stack into (B, C, g_len)
    x = torch.stack(xs, dim=0)  # (B, C, g_len)
    B, C, g_len = x.shape

    # pad last dim L→seq_len
    if g_len < seq_len:
        # pad: (left, right) on final (L) dim
        x = torch.nn.functional.pad(x, (0, seq_len - g_len), mode="constant", value=0)
    # now x is (B, C, seq_len)

    # flatten channels (B*C, 1, seq_len)
    # x_flat = x.reshape(B * C, 1, seq_len)
    x_flat = x  # (B, C, seq_len)

    # build a single-channel 2D mask:
    # 1 for real frames [0:g_len), 0 for padding [g_len:seq_len)
    base_mask = x.new_ones(seq_len, dtype=torch.long)
    base_mask[g_len:] = 0  # shape: (seq_len,)

    # repeat for every (sample,channel) row -> (B*C, seq_len)
    # mask_flat = base_mask.unsqueeze(0).repeat(B * C, 1)
    mask_flat = base_mask.unsqueeze(0).repeat(B, 1)  # (B, seq_len)

    if has_label:
        y = torch.stack(ys, dim=0)[:, 0]
        return x_flat, mask_flat, y
    return x_flat, mask_flat


# TODO to check and remove

"""
# get statistics for all data
data_dir = Path("/home/fatemeh/Downloads/bird/data")
csv_filename = "AnM533_20120515_20120516.csv"

count = 0
hists = []
files = list(data_dir.glob("*.csv"))
for data_file in files:
    hist, num_data_points = bd.stats_per_csv_file(data_file, plot=False)
    count += num_data_points
    hists.append(hist)

hists = np.array(hists, dtype=np.int64)
print(hists)
print(dict(zip(range(1, 11), np.sum(hists, axis=0))))
print(count)

count = 0
for data_file in files:
    ids, inds, gps_imus, labels, confs = bd.read_csv_bird_file(data_file)
    for l, c, i in zip(labels, confs, inds):
        if (c == 0) & (l!=0):
            print(data_file.stem, l, c, i)
            count += 1
print(count) # 78=1560/20
"""
