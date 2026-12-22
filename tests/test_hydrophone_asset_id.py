"""Offline regression tests for HydrophoneData.get_asset_ID (issue #204)."""

import io
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from obspy import UTCDateTime

from ooipy.hydrophone.basic import HydrophoneData

URL = "https://raw.githubusercontent.com/OOI-CabledArray/deployments/main/HYDBBA_deployments.csv"
REF = "CE02SHBP-LJ01D-11-HYDBBA106"
A12 = "ATOSU-58324-00012"
A14 = "ATOSU-58324-00014"
# Minimal LJ01D subset of HYDBBA_deployments.csv (OOI-CabledArray/deployments @ e1793ddd).
ROWS = [
    ("2014-09-10 15:43:00", "2015-08-01T00:00:00", A14),
    ("2023-08-22 14:50:00", "2024-08-15T20:13:00", A12),
    ("2024-08-19 14:55:00", "2025-08-15T00:20:00", A14),
    ("2025-08-28 15:17:00", "2026-08-09T19:27:00", A12),
    ("2026-08-09 22:38:00", "", A14),  # empty endTime: open-ended, currently deployed
]
CSV = "referenceDesignator,startTime,endTime,assetID\n" + "".join(
    f"{REF},{s},{e},{a}\n" for s, e, a in ROWS
)
DEPLOYMENTS = pd.read_csv(io.StringIO(CSV))


def _asset_id(start, end):
    start, end = UTCDateTime(start), UTCDateTime(end)
    hdata = HydrophoneData(
        data=np.zeros(2),
        header={"sampling_rate": 64000, "starttime": start},
        node="LJ01D",
    )
    hdata.stats.npts = int(round((end - start) * 64000)) + 1  # only the window span matters
    with patch.object(pd, "read_csv", return_value=DEPLOYMENTS) as fake:
        try:
            return hdata.get_asset_ID()
        finally:
            fake.assert_called_once_with(URL)


@pytest.mark.filterwarnings("error:Conversion of an array:DeprecationWarning")
@pytest.mark.parametrize(
    "start, end, expected",
    [
        ("2026-10-10T00:00:00", "2026-10-10T00:01:00", A14),  # open-ended deployment
        ("2025-03-01T00:00:00", "2025-03-01T00:01:00", A14),  # inside a closed deployment
        ("2024-02-01T00:00:00", "2024-02-01T00:01:00", A12),
    ],
)
def test_get_asset_ID_single_deployment(start, end, expected):
    assert _asset_id(start, end) == expected


@pytest.mark.parametrize(
    "start, end",
    [
        ("2025-08-20T00:00:00", "2025-08-20T00:01:00"),  # gap between deployments
        ("2014-01-01T00:00:00", "2014-01-01T00:01:00"),  # before the first deployment
        ("2026-08-09T20:00:00", "2026-08-09T20:01:00"),  # short gap before the open-ended row
        ("2025-08-14T23:50:00", "2025-08-15T00:30:00"),  # starts inside, ends in a gap
        ("2026-08-09T19:00:00", "2026-08-09T20:00:00"),  # starts inside, ends in a gap
        ("2026-08-09T20:00:00", "2026-08-09T23:00:00"),  # starts in a gap, ends open-ended
    ],
)
def test_get_asset_ID_gap_is_not_guessed(start, end):
    with pytest.raises(Exception, match="No single CE02SHBP-LJ01D-11-HYDBBA106 deployment"):
        _asset_id(start, end)


@pytest.mark.parametrize(
    "start, end",
    [
        ("2025-03-01T00:00:00", "2025-09-01T00:00:00"),  # two closed deployments
        ("2026-08-01T00:00:00", "2026-10-10T00:00:00"),  # closed then open-ended
    ],
)
def test_get_asset_ID_multiple_deployments_still_raises(start, end):
    with pytest.raises(Exception, match="involves multiple"):
        _asset_id(start, end)
