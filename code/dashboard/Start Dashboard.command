#!/bin/bash
set -eu
script=${BASH_SOURCE[0]}
if [[ $script == */* ]]; then
    cd -- "${script%/*}"
fi
cd ..
export PATH="$PATH:/opt/homebrew/bin:/usr/local/bin:/Library/Frameworks/Python.framework/Versions/3.13/bin"
if [ -x .venv/bin/python ]; then
  exec .venv/bin/python dashboard/launch_dashboard.py "$@"
fi
for candidate in python3.13 python3 python; do
  if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 13))'; then
    exec "$candidate" dashboard/launch_dashboard.py "$@"
  fi
done
echo 'Install Python 3.13, then run this launcher again. See README.md.' >&2
exit 1
