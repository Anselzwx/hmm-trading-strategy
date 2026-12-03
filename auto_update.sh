#!/bin/bash
# 每日自动更新（cron：工作日 09:00，13:00 补跑；当天成功过就跳过）
# precompute → signal_generator → 只提交 results/ signals/ 并推送；Streamlit Cloud 自动读到新数据
set -o pipefail
cd "$(dirname "$0")" || exit 1
PY=/opt/anaconda3/bin/python3
exec >> auto_update.log 2>&1
echo "===== $(date '+%F %T') 开始 ====="

LOCK=/tmp/hmm_auto_update.lock
if ! mkdir "$LOCK" 2>/dev/null; then
    echo "上一次更新还在跑，跳过"
    exit 0
fi
trap 'rmdir "$LOCK"' EXIT

# 工作日 09:00 / 13:00 各排一次：当天已成功更新就跳过
DONE="$HOME/.hmm_auto_update_done"
if [ "$(cat "$DONE" 2>/dev/null)" = "$(date +%F)" ]; then
    echo "今天已更新过，跳过"
    exit 0
fi
# 睡眠后网络请求可能挂死：precompute 最多 40 分钟、signal_generator 最多 15 分钟
T() { local s=$1; shift; perl -e 'alarm shift; exec @ARGV' "$s" "$@"; }

T 2400 $PY precompute.py 2>&1 | grep -v "not converging" | grep -E "处理|失败|⚠️|完成|CAGR|Error|Traceback" || { echo "❌ precompute 失败"; exit 1; }
T 900 $PY signal_generator.py 2>&1 | grep -E "Output written|Error|Traceback" || { echo "❌ signal_generator 失败"; exit 1; }

git add results/ signals/
if git diff --cached --quiet; then
    echo "没有数据变化，不提交"
    date +%F > "$DONE"
else
    git commit -q -m "Data update $(date +%F)（自动）" && git push -q origin main && echo "✅ 已推送 $(git log --oneline -1)" && date +%F > "$DONE" || echo "❌ 提交/推送失败"
fi
echo "===== $(date '+%F %T') 结束 ====="
