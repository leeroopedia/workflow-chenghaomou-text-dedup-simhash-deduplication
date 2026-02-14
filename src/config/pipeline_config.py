"""Top-level pipeline configuration loaded from TOML files."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import sys

if sys.version_info >= (3, 11):
    import tomllib as tomli
else:
    import tomli


@dataclass
class InputConfig:
    """Configuration for data input."""

    input_type: str = "local_files"
    file_type: str = "parquet"
    read_arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class OutputConfig:
    """Configuration for pipeline output."""

    output_dir: str = "output"
    skip_filtering: bool = False
    clean_cache: bool = False
    save_clusters: bool = False
    keep_index_column: bool = False
    keep_cluster_column: bool = False


@dataclass
class DebugConfig:
    """Debug and profiling configuration."""

    enable_profiling: bool = False


@dataclass
class PipelineConfig:
    """Top-level pipeline configuration combining input, algorithm, output, and debug settings.

    Attributes
    ----------
    input : InputConfig
        Input data source configuration.
    algorithm : dict[str, Any]
        Algorithm-specific parameters (parsed into SimHashConfig separately).
    output : OutputConfig
        Output behavior configuration.
    debug : DebugConfig
        Debug and profiling settings.
    """

    input: InputConfig = field(default_factory=InputConfig)
    algorithm: dict[str, Any] = field(default_factory=dict)
    output: OutputConfig = field(default_factory=OutputConfig)
    debug: DebugConfig = field(default_factory=DebugConfig)

    @classmethod
    def from_toml(cls, toml_path: str | Path) -> PipelineConfig:
        """Load pipeline configuration from a TOML file.

        Parameters
        ----------
        toml_path : str | Path
            Path to the TOML configuration file.

        Returns
        -------
        PipelineConfig
            The loaded configuration.

        Raises
        ------
        FileNotFoundError
            If the TOML file does not exist.
        """
        path = Path(toml_path)
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")

        with open(path, "rb") as f:
            data = tomli.load(f)

        input_data = data.get("input", {})
        input_config = InputConfig(
            input_type=input_data.get("input_type", "local_files"),
            file_type=input_data.get("file_type", "parquet"),
            read_arguments=input_data.get("read_arguments", {}),
        )

        output_data = data.get("output", {})
        output_config = OutputConfig(
            output_dir=output_data.get("output_dir", "output"),
            skip_filtering=output_data.get("skip_filtering", False),
            clean_cache=output_data.get("clean_cache", False),
            save_clusters=output_data.get("save_clusters", False),
            keep_index_column=output_data.get("keep_index_column", False),
            keep_cluster_column=output_data.get("keep_cluster_column", False),
        )

        debug_data = data.get("debug", {})
        debug_config = DebugConfig(
            enable_profiling=debug_data.get("enable_profiling", False),
        )

        algorithm_data = data.get("algorithm", {})

        return cls(
            input=input_config,
            algorithm=algorithm_data,
            output=output_config,
            debug=debug_config,
        )
