#!/bin/bash
# Run Kern training on the Biren GPU. Sets the SDK env the container needs,
# then calls train.py with --device privateuseone (the torch name for supa).
set -e
SDK=/usr/local/birensupa/sdk/1.9.0.0.rc1
export LD_LIBRARY_PATH=$(find /usr/local/birensupa -name '*.so*' -printf '%h\n' 2>/dev/null | sort -u | tr '\n' ':')$LD_LIBRARY_PATH
export PYTHONPATH=$SDK/sulib/lib:$PYTHONPATH
export PATH=$SDK/brcc/bin:$PATH
exec python blockmoe/train.py --device privateuseone "$@"
