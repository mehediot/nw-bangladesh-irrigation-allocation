#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
bash rerun.sh
bash validate.sh
python checks/publication.py
