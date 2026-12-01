#!/usr/bin/env bash
# Copy a run folder (checkpoints, logs, metrics) to the private Hugging Face dataset, which every cluster can read.
#   backup_run.sh RUN_DIR [uma|orb]          one copy
#   backup_run.sh RUN_DIR [uma|orb] 30       repeat every 30 minutes (start it next to the job, in tmux or with &)
# Target: backups/<host>/<run folder name>/ in andreasburger/HIP-{UMA,OrbMol}-OMol25-private-evaluations.
# Needs a Hugging Face token (HF_TOKEN or `hf auth login`). Never point REPO at a public repository.
set -euo pipefail
DIR=${1:?run folder}
FAMILY=${2:-uma}
EVERY=${3:-0}
case $FAMILY in
    uma) REPO=andreasburger/HIP-UMA-OMol25-private-evaluations ;;
    orb) REPO=andreasburger/HIP-OrbMol-OMol25-private-evaluations ;;
    *) echo "family must be uma or orb" >&2; exit 2 ;;
esac
DEST=backups/$(hostname -s)/$(basename "$(cd "$DIR" && pwd)")
PY=python3
python3 -c "import huggingface_hub" 2>/dev/null || PY="uv run --with huggingface_hub python"
while :; do
    $PY - "$DIR" "$REPO" "$DEST" <<'EOF' || echo "backup failed $(date -u +%FT%TZ)" >&2
import sys
from huggingface_hub import HfApi
d, repo, dest = sys.argv[1:]
api = HfApi()
assert api.repo_info(repo, repo_type="dataset").private, f"{repo} is not private"
api.upload_folder(folder_path=d, repo_id=repo, repo_type="dataset", path_in_repo=dest,
                  allow_patterns=["*.pt", "*.json", "*.jsonl", "*.csv", "*.npz", "*.parquet", "*.log", "*.md", "*.txt"],
                  ignore_patterns=["**/.cache/**", ".cache/**", "**/triton/**", "**/tmp/**", "**/__pycache__/**"],
                  commit_message=f"backup {dest}")
print(f"backup ok: {repo}/{dest}")
EOF
    [ "$EVERY" -gt 0 ] || break
    sleep $((EVERY * 60))
done
