import numpy as np
import pandas as pd
import pytest

from ktdashboard.dashboard import Dashboard, is_parquet


@pytest.fixture
def parquet_file(tmp_path):
    """A table like a tuning run for two problem sizes, with a list and a string column."""
    rows = []
    for size, n in ((16, 6), (32, 4)):
        for i in range(n):
            rows.append(
                {
                    "m_global": size,
                    "block_size_x": 32,
                    "NBUFFER": 1 + i % 2,
                    "time": 1.0 + i,
                    "TFLOPS": 10.0 * (i + 1),
                    "times": [1.0, 2.0],
                    "timestamp": f"2026-01-0{i + 1}",
                }
            )
    path = tmp_path / "kernel_on_device.parquet"
    pd.DataFrame(rows).to_parquet(path)
    return str(path)


def test_detects_parquet(parquet_file):
    assert is_parquet(parquet_file)


def test_json_is_not_parquet():
    assert not is_parquet("tests/test_cache_1000.json")


def test_tune_params_are_integer_columns_with_few_values(parquet_file):
    d = Dashboard(parquet_file)
    assert d.tune_params_keys == ["m_global", "block_size_x", "NBUFFER"]
    assert d.single_value_tune_param_keys == ["block_size_x"]
    assert d.tune_param_keys == ["m_global", "NBUFFER"]


def test_list_and_string_columns_are_dropped(parquet_file):
    d = Dashboard(parquet_file)
    assert "times" not in d.data_df.columns
    assert "timestamp" not in d.data_df.columns


def test_name_and_objective(parquet_file):
    d = Dashboard(parquet_file)
    assert d.kernel_name == "kernel_on_device"
    assert d.objective == "time"
    assert d.default_key == "TFLOPS"


def test_most_common_problem_size_is_preselected(parquet_file):
    d = Dashboard(parquet_file)
    assert d.default_selection["m_global"] == [16]
    assert d.default_selection["NBUFFER"] == [1, 2]
    assert len(d.get_filtered_df()) == 6
    # plain Python numbers, not numpy numbers
    assert type(d.default_selection["m_global"][0]) is int


def test_no_live_updates(parquet_file):
    d = Dashboard(parquet_file)
    assert d.read_new_contents() == []
    d.close()


def test_json_selects_everything():
    d = Dashboard("tests/test_cache_1000.json")
    for key, values in d.default_selection.items():
        assert values == d.all_tune_params[key]
