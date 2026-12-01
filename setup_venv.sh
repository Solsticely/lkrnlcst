#!/usr/bin/env bash
set -euxo pipefail
cd "$(dirname "$(realpath -- "$BASH_SOURCE")")"

# Create venv
python3 -m venv ./venv
# Source venv
source ./venv/bin/activate

# Install packages
python3 -m pip install -r ./requirements.txt

# Report installed packages
python3 -m pip freeze

printf '\n\n\033[33;1m  ===   Run `source ./venv/bin/activate` before you start work!   ===\033[0m\n\n\n'
