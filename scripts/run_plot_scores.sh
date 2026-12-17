set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

uv run --project "${PROJECT_ROOT}" python "${PROJECT_ROOT}/src/senbiki_kadai/plot_scores.py" \
    --scores "${PROJECT_ROOT}/output/score/scores.csv" \
    --out-dir "${PROJECT_ROOT}/output/score"
