import config
import controlled_v1_v2 as cv
import experiments as ex
import params
from test_leakage import synthetic_bars


def test_only_the_gap_rule_differs_and_v2_reproduces_the_main_split():
    raw = synthetic_bars(4000).assign(real_volume=0)
    raw = raw.drop(index=range(1000, 1004)).drop(index=range(3600, 3604)).reset_index(drop=True)   # 20-minute holes
    before = params.GAP_MIN_HOURS
    with ex.settings("M5", 12):
        data = {}
        for name, hours in cv.VARIANTS.items():
            with cv.gap_min_hours(hours):
                data[name] = ex.prepare(raw, "M5")[1]
        _, va, te = ex.split3(data["v2_weekend"], 12)
        split = cv.split_at(data["v2_weekend"], va["time"].iloc[0], te["time"].iloc[0], 12)
        for ours, main in zip(split, ex.split3(data["v2_weekend"], 12)):
            assert ours.equals(main)
    assert params.GAP_MIN_HOURS == before and config.TIMEFRAME == "M5"
    assert set(data["v1_strict"]["time"]) < set(data["v2_weekend"]["time"])
