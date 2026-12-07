#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_version="${PYTHON_VERSION:-3.12.12}"
pyenv_root="${PYENV_ROOT:-$HOME/.pyenv}"

if ! command -v pyenv >/dev/null 2>&1 && [[ -x "$pyenv_root/bin/pyenv" ]]; then
    export PATH="$pyenv_root/bin:$PATH"
fi

if ! command -v pyenv >/dev/null 2>&1; then
    if ! command -v brew >/dev/null 2>&1; then
        printf 'Install Homebrew and pyenv first: https://brew.sh/\n' >&2
        exit 1
    fi
    brew install pyenv
fi

pyenv install -s "$python_version"
PYENV_VERSION="$python_version" pyenv exec python -m venv "$project_dir/.venv"
"$project_dir/.venv/bin/python" -m pip install --upgrade pip
"$project_dir/.venv/bin/python" -m pip install numpy pandas scipy matplotlib

printf '\nSetup complete. Run:\n'
printf '  source %q\n' "$project_dir/.venv/bin/activate"
printf '  python %q --ref trainer.fit --test crank.fit\n' "$project_dir/power_compare.py"