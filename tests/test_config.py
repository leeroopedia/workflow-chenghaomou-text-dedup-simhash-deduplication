"""Tests for configuration loading."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config.pipeline_config import PipelineConfig
from src.config.simhash_config import SimHashConfig


class TestSimHashConfig:
    def test_default_config(self):
        cfg = SimHashConfig(text_column="text")
        assert cfg.f == 64
        assert cfg.bit_diff == 3
        assert cfg.num_bucket == 4
        assert cfg.ngram_size == 3

    def test_invalid_bucket_diff(self):
        with pytest.raises(ValueError, match="num_bucket.*must be greater"):
            SimHashConfig(text_column="text", num_bucket=3, bit_diff=3)

    def test_from_dict(self):
        data = {
            "text_column": "content",
            "f": 128,
            "bit_diff": 4,
            "num_bucket": 6,
            "ngram_size": 5,
            "unknown_field": "ignored",
        }
        cfg = SimHashConfig.from_dict(data)
        assert cfg.text_column == "content"
        assert cfg.f == 128
        assert cfg.bit_diff == 4
        assert cfg.num_bucket == 6

    def test_permutations_created(self):
        cfg = SimHashConfig(text_column="text")
        assert len(cfg._perms) > 0

    def test_hash_func(self):
        cfg = SimHashConfig(text_column="text", f=64)
        h = cfg.hash_func(b"test")
        assert isinstance(h, int)

    def test_get_ngrams_func(self):
        cfg = SimHashConfig(text_column="text", ngram_size=3, min_length=3)
        func = cfg.get_ngrams_func()
        result = func("hello world this is a test")
        assert len(result) > 0
        assert all(isinstance(t, bytes) for t in result)


class TestPipelineConfig:
    def test_from_toml(self, tmp_path):
        toml_content = """
[input]
input_type = "local_files"
file_type = "parquet"

[input.read_arguments]
path = "data/input"
split = "train"

[algorithm]
algorithm_name = "simhash"
text_column = "text"
f = 64
bit_diff = 3
num_bucket = 4

[output]
output_dir = "output"

[debug]
enable_profiling = false
"""
        toml_file = tmp_path / "test_config.toml"
        toml_file.write_text(toml_content)

        cfg = PipelineConfig.from_toml(toml_file)
        assert cfg.input.input_type == "local_files"
        assert cfg.algorithm["text_column"] == "text"
        assert cfg.output.output_dir == "output"

    def test_missing_toml_raises(self):
        with pytest.raises(FileNotFoundError):
            PipelineConfig.from_toml("/nonexistent/path.toml")
