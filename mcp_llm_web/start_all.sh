#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! command -v python >/dev/null || ! command -v node >/dev/null; then
    echo "请先激活后端 Python 环境，并把 Node.js 加入 PATH。" >&2
    exit 1
fi
if [[ ! -f "$project_dir/frontend/node_modules/vite/bin/vite.js" ]]; then
    echo "请先在 mcp_llm_web/frontend 中运行 npm ci。" >&2
    exit 1
fi

(
    cd "$project_dir/backend"
    exec python -m uvicorn main:app --host 127.0.0.1 --port 8001
) &
backend_pid=$!

(
    cd "$project_dir/frontend"
    exec node node_modules/vite/bin/vite.js --strictPort
) &
frontend_pid=$!

cleanup() {
    kill "$backend_pid" "$frontend_pid" 2>/dev/null || true
    wait "$backend_pid" "$frontend_pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "前端 http://localhost:5173"
echo "API 文档 http://127.0.0.1:8001/docs"
echo "按 Ctrl+C 停止前后端。"
wait -n "$backend_pid" "$frontend_pid"
