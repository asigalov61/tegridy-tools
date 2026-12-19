#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
    "${PYTHON:-python3}" -m venv .venv
fi
.venv/bin/python -m pip install --disable-pip-version-check -r requirements.txt
export KARAOKE_BROWSER="${KARAOKE_BROWSER:-1}"
exec .venv/bin/python app.py
