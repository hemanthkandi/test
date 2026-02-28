"""
InfluxDB Reader
Efficient batch + streaming fetch from InfluxDB 1.x.
Uses generator pattern to avoid loading all data into memory at once.
"""

import numpy as np
import time
from typing import Generator, Optional, List, Dict
from influxdb import InfluxDBClient

from features import ALL_FLOW_FIELDS, parse_row, RawTick, FeatureExtractor

# ── Config
INFLUXDB_HOST     = "localhost"
INFLUXDB_PORT     = 8086
INFLUXDB_USER     = "admin"
INFLUXDB_PASSWORD = "yourpassword"
INFLUXDB_DATABASE = "bndb"
MEASUREMENT       = "trading_data"

# Fields to SELECT from InfluxDB (BBN + all 44 flow fields)
_SELECT_FIELDS = ", ".join(["BBN"] + ALL_FLOW_FIELDS)
_SELECT_QUERY  = f'SELECT {_SELECT_FIELDS} FROM "{MEASUREMENT}"'


def connect() -> InfluxDBClient:
    return InfluxDBClient(
        host=INFLUXDB_HOST, port=INFLUXDB_PORT,
        username=INFLUXDB_USER, password=INFLUXDB_PASSWORD,
        database=INFLUXDB_DATABASE
    )


def fetch_historical(
    client:     InfluxDBClient,
    limit:      int = 10000,
    print_fn         = print,
) -> Optional[Dict]:
    """
    Fetch historical rows.
    Returns dict with:
      'feature_matrix'  : np.ndarray (T, N_FEATURES)
      'bbn_series'      : np.ndarray (T,)
      'timestamps'      : list of str
      'n_rows'          : int
    Returns None if not enough data.
    """
    query = f'{_SELECT_QUERY} ORDER BY time ASC LIMIT {limit}'
    print_fn(f"   Querying InfluxDB: last {limit} rows...")

    t0     = time.perf_counter()
    result = client.query(query)
    rows   = list(result.get_points(measurement=MEASUREMENT))
    elapsed = time.perf_counter() - t0

    if not rows:
        print_fn("   ❌  No data in InfluxDB")
        return None

    print_fn(f"   ✅  {len(rows)} rows fetched in {elapsed:.2f}s")

    extractor  = FeatureExtractor()
    feat_list  = []
    bbn_list   = []
    ts_list    = []
    skipped    = 0

    for row in rows:
        # Add unix timestamp for internal use
        row['_time_unix'] = 0   # not critical for features
        tick = parse_row(row)
        if tick is None:
            skipped += 1
            continue
        feat = extractor.extract(tick).copy()
        feat_list.append(feat)
        bbn_list.append(tick.bbn)
        ts_list.append(row.get('time', ''))

    if skipped:
        print_fn(f"   ⚠  {skipped} rows skipped (missing fields)")

    if len(feat_list) < 50:
        print_fn(f"   ❌  Only {len(feat_list)} valid rows — need at least 50")
        return None

    return {
        'feature_matrix' : np.array(feat_list,  dtype=np.float32),
        'bbn_series'     : np.array(bbn_list,   dtype=np.float64),
        'timestamps'     : ts_list,
        'n_rows'         : len(feat_list),
    }


def fetch_latest_n(
    client:  InfluxDBClient,
    n:       int = 25,
) -> Optional[List[Dict]]:
    """
    Fetch the most recent N rows.
    Returns list of raw row dicts, sorted oldest-first.
    """
    query  = f'{_SELECT_QUERY} ORDER BY time DESC LIMIT {n}'
    result = client.query(query)
    rows   = list(result.get_points(measurement=MEASUREMENT))
    if not rows:
        return None
    return list(reversed(rows))   # oldest first


def stream_latest(
    client:        InfluxDBClient,
    poll_seconds:  float = 3.0,
    print_fn              = print,
) -> Generator[RawTick, None, None]:
    """
    Generator that yields new RawTicks as they arrive.
    Tracks last seen timestamp to avoid duplicates.
    """
    last_ts = None

    while True:
        try:
            query  = f'{_SELECT_QUERY} ORDER BY time DESC LIMIT 1'
            result = client.query(query)
            rows   = list(result.get_points(measurement=MEASUREMENT))

            if rows:
                row = rows[0]
                ts  = row.get('time', '')
                if ts != last_ts:
                    last_ts = ts
                    row['_time_unix'] = 0
                    tick = parse_row(row)
                    if tick is not None:
                        yield tick

        except Exception as e:
            print_fn(f"   ⚠  DB read error: {e}")

        time.sleep(poll_seconds)
