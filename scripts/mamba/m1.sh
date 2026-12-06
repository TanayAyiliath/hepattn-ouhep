#!/bin/bash
# M1: unit tests, then the encoder benchmark (benchmark failure does not fail the tests' verdict line).
set -uo pipefail
mkdir -p /scratch/tanay/mamba/M1
pytest tests/models/test_mamba_encoder.py -v -s; rc=$?
echo "UNIT TESTS exit=$rc"
python scripts/mamba/bench_encoder.py --sizes 20000 40000 60000 --out /scratch/tanay/mamba/M1/bench.json; b=$?
echo "BENCH exit=$b"
exit $(( rc != 0 || b != 0 ))
