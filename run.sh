#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f "$HOME/mldl/.mldl/bin/activate" ]; then
  source "$HOME/mldl/.mldl/bin/activate"
fi
if [ -d "$HOME/.local/part-d-cv/cv2" ]; then
  export PYTHONPATH="$HOME/.local/part-d-cv${PYTHONPATH:+:$PYTHONPATH}"
fi
if [ "${1:-}" = test ]; then
  python -m unittest discover -s tests -p 'test_part_d.py' -v
  exec python -m unittest discover -s tests -p 'test_prototype.py' -v
fi
if [ "${1:-}" = all ]; then
  exec python -m unittest discover -s tests -v
fi
exec python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
