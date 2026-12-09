from typing import Dict, Any, List
import json
import os
import re
import pandas as pd

# Integer columns in a parquet file with at most this many distinct values are
# tunable parameters (or problem sizes), the others are results
MAX_TUNE_PARAM_VALUES = 20

# Tunable parameters that give the problem size, for example "m_global".
# The dashboard preselects the most common problem size of a parquet file.
PROBLEM_SIZE_KEY = re.compile(r"(_global|^batch_size)$")


def is_parquet(path: str) -> bool:
    """Parquet files start with the bytes "PAR1"."""
    with open(path, "rb") as f:
        return f.read(4) == b"PAR1"


def read_parquet_as_cache(path: str) -> Dict[str, Any]:
    """Read a parquet file into the same structure as a JSON cache file.

    A parquet file has no metadata, so the tunable parameters are the integer
    columns with few distinct values. The file name gives the kernel name.
    """
    df = pd.read_parquet(path)

    # Keep numeric columns only. Lists (for example the "times" column) and
    # strings (for example a timestamp) cannot be plotted.
    numeric = [
        c
        for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
    ]
    df = df[numeric]

    tune_params_keys = [
        c
        for c in df.columns
        if pd.api.types.is_integer_dtype(df[c]) and df[c].nunique() <= MAX_TUNE_PARAM_VALUES
    ]
    tune_params = {k: sorted(df[k].unique().tolist()) for k in tune_params_keys}

    if "time" in df.columns:
        objective = "time"
    else:
        floats = [c for c in df.columns if pd.api.types.is_float_dtype(df[c])]
        objective = floats[0] if floats else df.columns[0]

    name = os.path.splitext(os.path.basename(path))[0]
    return {
        "kernel_name": name,
        "device_name": "",  # a parquet file does not say which device it ran on
        "objective": objective,
        "tune_params_keys": tune_params_keys,
        "tune_params": tune_params,
        "cache": dict(enumerate(df.to_dict("records"))),
    }


class Dashboard:
    def __init__(self, cache_file: str):
        self.cache_file = cache_file

        if is_parquet(cache_file):
            # A parquet file is complete, there is nothing to read later
            self.cache_file_handle = None
            cached_data = read_parquet_as_cache(cache_file)
        else:
            # Open cachefile for reading appended results
            self.cache_file_handle = open(cache_file, "r")
            filestr = self.cache_file_handle.read().strip()

            # Try to be tolerant for trailing missing brackets or commas
            if filestr and not filestr.endswith("}\n}"):
                if filestr[-1] == ",":
                    filestr = filestr[:-1]
                filestr = filestr + "}\n}"

            cached_data = json.loads(filestr) if filestr else {}

        self.kernel_name = cached_data.get("kernel_name", "<unknown>")
        self.device_name = cached_data.get("device_name", "<unknown>")
        self.objective = cached_data.get("objective", "time")
        # newer cache files store a list of objectives, use the first one
        if isinstance(self.objective, list):
            self.objective = self.objective[0]

        # raw performance records
        data = list(cached_data.get("cache", {}).values())
        data = [d for d in data if self.is_valid(d)]

        self.index = len(data)
        self._all_data = data

        # tune parameters
        self.tune_params_keys = cached_data.get("tune_params_keys", [])
        self.all_tune_params: Dict[str, List[Any]] = {}
        for key in self.tune_params_keys:
            values = cached_data.get("tune_params", {}).get(key, [])
            for row in data:
                if row.get(key) not in values:
                    values = sorted(values + [row.get(key)])
            self.all_tune_params[key] = values

        # find keys
        self.single_value_tune_param_keys = [
            k for k in self.tune_params_keys if len(self.all_tune_params[k]) == 1
        ]
        self.tune_param_keys = [
            k
            for k in self.tune_params_keys
            if k not in self.single_value_tune_param_keys
        ]

        scalar_value_keys = [
            k
            for k in (data[0].keys() if data else [])
            if not isinstance(data[0][k], list)
            and k not in self.single_value_tune_param_keys
        ]
        self.scalar_value_keys = scalar_value_keys
        self.output_keys = [
            k for k in scalar_value_keys if k not in self.tune_param_keys
        ]
        self.float_keys = [
            k for k in self.output_keys if isinstance(data[0].get(k), float) if data
        ]

        # prepare DataFrame
        self.data_df = (
            pd.DataFrame(data)[self.scalar_value_keys]
            if len(self.scalar_value_keys) > 0
            else pd.DataFrame()
        )
        self.data_df = self.data_df.reset_index(drop=True)
        if not self.data_df.empty:
            self.data_df.insert(0, "index", self.data_df.index.astype(int))

        # categorical conversion for tune params
        for key in self.tune_param_keys:
            if key in self.data_df.columns:
                self.data_df[key] = pd.Categorical(
                    self.data_df[key],
                    categories=self.all_tune_params[key],
                    ordered=True,
                )

        # selections for filtering
        self.selected_tune_params = {
            key: self.all_tune_params[key].copy() for key in self.tune_param_keys
        }
        self.preselect_problem_size()
        # remember the start state for the user interface
        self.default_selection = {
            k: list(v) for k, v in self.selected_tune_params.items()
        }

    def is_valid(self, record: Dict[str, Any]) -> bool:
        """Failed configurations have no objective value, or a placeholder for it."""
        value = record.get(self.objective)
        return value is not None and value != 1e20 and not isinstance(value, str)

    @property
    def title(self) -> str:
        """Heading for the plot. A missing device name is left out."""
        if self.device_name and self.device_name != "<unknown>":
            return f"Auto-tuning {self.kernel_name} on {self.device_name}"
        return f"Auto-tuning {self.kernel_name}"

    @property
    def default_key(self) -> str:
        """The variable to plot first."""
        for key in ("GFLOP/s", "TFLOPS", "time"):
            if key in self.scalar_value_keys:
                return key
        return self.scalar_value_keys[0]

    def preselect_problem_size(self):
        """Start with the most common problem size, if the file has several.

        Results for different problem sizes in one plot are hard to read.
        """
        keys = [k for k in self.tune_param_keys if PROBLEM_SIZE_KEY.search(k)]
        if not keys or self.data_df.empty:
            return
        counts = self.data_df.groupby(keys, observed=True).size()
        most_common = counts.idxmax()
        if len(keys) == 1:
            most_common = (most_common,)
        for key, value in zip(keys, most_common):
            self.selected_tune_params[key] = [getattr(value, "item", lambda: value)()]

    def close(self):
        if self.cache_file_handle is None:
            return
        try:
            self.cache_file_handle.close()
        except Exception:
            pass

    def get_filtered_df(self) -> pd.DataFrame:
        """Return filtered DataFrame based on selected_tune_params."""
        mask = pd.Series(True, index=self.data_df.index)
        for k, v in self.selected_tune_params.items():
            mask &= self.data_df[k].isin(v)
        return self.data_df[mask]

    def update_selection(self, key: str, values: List[Any]):
        """Update selection for a tune parameter."""
        self.selected_tune_params[key] = values

    def get_stream_for_index(self, i: int) -> Dict[str, List[Any]]:
        """Return a stream dict for a single element at index i."""
        element = self._all_data[i]
        stream_dict = {
            k: [v]
            for k, v in dict(element, index=i).items()
            if k in ["index"] + self.scalar_value_keys
        }
        return stream_dict

    def read_new_contents(self) -> List[Dict[str, List[Any]]]:
        """Read appended JSON from the cachefile and return list of stream_dicts for new entries."""
        stream_dicts = []
        if self.cache_file_handle is None:
            return stream_dicts
        new_contents = self.cache_file_handle.read().strip()
        if new_contents:
            # process new contents (parse as JSON, make into dict that goes into source.stream)
            new_contents_json = "{" + new_contents[:-1] + "}"
            new_data = [
                d for d in json.loads(new_contents_json).values() if self.is_valid(d)
            ]
            for i, element in enumerate(new_data):
                stream_dict = {
                    k: [v]
                    for k, v in dict(element, index=self.index + i).items()
                    if k in ["index"] + self.scalar_value_keys
                }
                stream_dicts.append(stream_dict)
            self.index += len(new_data)
        return stream_dicts
