set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${1:-${PROJECT_ROOT}/config/extract_line.toml}"

uv run --project "${PROJECT_ROOT}" python "${PROJECT_ROOT}/src/senbiki_kadai/extract_line.py" \
    --config "${CONFIG}" \
    --root "${PROJECT_ROOT}"