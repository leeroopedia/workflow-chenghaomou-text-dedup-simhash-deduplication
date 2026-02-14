#!/usr/bin/env python3
"""
Run the SimHash deduplication pipeline.

This script is the main entry point for running near-duplicate text detection
using SimHash fingerprinting with bit-difference bucketing and Union-Find clustering.

Usage:
    python scripts/run_pipeline.py --config config/default.toml
    python scripts/run_pipeline.py --config config/default.toml --output-dir output/my_run
    python scripts/run_pipeline.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config.pipeline_config import PipelineConfig
from src.config.simhash_config import SimHashConfig
from src.pipeline import run_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SimHash Deduplication Pipeline - detect and remove near-duplicate text documents.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with default configuration
  python scripts/run_pipeline.py --config config/default.toml

  # Override output directory
  python scripts/run_pipeline.py --config config/default.toml --output-dir results/

  # Enable false positive verification
  python scripts/run_pipeline.py --config config/default.toml --check-false-positive

  # Customize SimHash parameters
  python scripts/run_pipeline.py --config config/default.toml --bit-diff 4 --f 128
""",
    )

    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the TOML configuration file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override the output directory from the config.",
    )
    parser.add_argument(
        "--check-false-positive",
        action="store_true",
        default=None,
        help="Enable false positive verification using Jaccard similarity.",
    )
    parser.add_argument(
        "--bit-diff",
        type=int,
        default=None,
        help="Override the maximum Hamming distance threshold.",
    )
    parser.add_argument(
        "--f",
        type=int,
        default=None,
        dest="fingerprint_bits",
        help="Override the fingerprint bit length (64 or 128).",
    )
    parser.add_argument(
        "--ngram-size",
        type=int,
        default=None,
        help="Override the n-gram size for tokenization.",
    )
    parser.add_argument(
        "--num-proc",
        type=int,
        default=None,
        help="Override the number of parallel processes.",
    )

    args = parser.parse_args()

    # Load configuration
    logger.info(f"Loading configuration from {args.config}")
    config = PipelineConfig.from_toml(args.config)

    # Apply CLI overrides to output config
    if args.output_dir is not None:
        config.output.output_dir = args.output_dir

    # Build algorithm config with optional CLI overrides
    algo_dict = dict(config.algorithm)
    if args.check_false_positive is not None:
        algo_dict["check_false_positive"] = args.check_false_positive
    if args.bit_diff is not None:
        algo_dict["bit_diff"] = args.bit_diff
    if args.fingerprint_bits is not None:
        algo_dict["f"] = args.fingerprint_bits
    if args.ngram_size is not None:
        algo_dict["ngram_size"] = args.ngram_size
    if args.num_proc is not None:
        algo_dict["num_proc"] = args.num_proc

    algo = SimHashConfig.from_dict(algo_dict)

    logger.info(f"Algorithm: SimHash (f={algo.f}, bit_diff={algo.bit_diff}, "
                f"ngram_size={algo.ngram_size}, num_bucket={algo.num_bucket})")
    logger.info(f"Input: {config.input.input_type} ({config.input.read_arguments})")
    logger.info(f"Output: {config.output.output_dir}")

    # Run the pipeline
    run_pipeline(config, algo)
    logger.info("Pipeline completed successfully!")


if __name__ == "__main__":
    main()
