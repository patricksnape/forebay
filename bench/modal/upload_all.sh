#!/bin/bash
# Upload everything a Modal run stages (runbook.py PACKED + PLAIN, and wflw-meta) to the Volume 'forebay-data'.
# Resumable: modal-upload-manifest.txt lists what is already up. `upload_all.sh --dry-run` prints what it would do.
set -eu
DRY=${1:-}
cd "$(dirname "$0")"
UV=${UV:-uv}
PY="$UV run --no-project --with modal python"
roots() { python3 -c "
import ast; m = ast.parse(open('runbook.py').read())
v = {n.targets[0].id: ast.literal_eval(n.value) for n in m.body if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') in ('PACKED', 'PLAIN')}
print(' '.join(r for r in v['$1'] if r != 'wflw-meta'))"; }
echo "=== packed $(date)"; $PY upload.py $DRY --pack $(roots PACKED)
echo "=== plain $(date)"; $PY upload.py $DRY $(roots PLAIN)
echo "=== wflw-meta $(date)"; $PY upload.py $DRY --as wflw-meta/train.tsv ~/data/wflw/meta/train.tsv
echo "=== done $(date)"
