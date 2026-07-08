#!/bin/bash
# pr_review.sh — Checklist to run before approving any PR to develop.
# Usage: bash scripts/pr_review.sh <branch-name>

BRANCH="${1:-$(git rev-parse --abbrev-ref HEAD)}"
echo "========================================"
echo "PR Review Checklist — Branch: $BRANCH"
echo "========================================"

echo ""
echo "[1] Checking for hardcoded paths (data/, checkpoints/, /home)..."
PATHS=$(git diff origin/develop...HEAD -- '*.py' '*.ipynb' | grep -E '^\+.*["'"'"'](/data|/home|/checkpoints|data/raw|checkpoints/)' | grep -v '^\+\+\+')
if [ -n "$PATHS" ]; then
    echo "    WARNING: Possible hardcoded paths found:"
    echo "$PATHS"
else
    echo "    No hardcoded paths detected."
fi

echo ""
echo "[2] Checking for accidentally staged data files..."
DATA_FILES=$(git diff origin/develop...HEAD --name-only | grep -E '(data/|\.json$|\.csv$|\.pt$|\.npy$)')
if [ -n "$DATA_FILES" ]; then
    echo "    WARNING: Data/model files in PR:"
    echo "$DATA_FILES"
else
    echo "    No data files in PR."
fi

echo ""
echo "[3] Checking notebook output cells..."
NB_WITH_OUTPUT=$(git diff origin/develop...HEAD --name-only | grep '\.ipynb$')
for nb in $NB_WITH_OUTPUT; do
    if git show HEAD:"$nb" 2>/dev/null | python3 -c "
import json, sys
nb = json.load(sys.stdin)
has_output = any(
    cell.get('outputs') or cell.get('execution_count')
    for cell in nb.get('cells', [])
)
sys.exit(0 if not has_output else 1)
" 2>/dev/null; then
        echo "    $nb — outputs stripped"
    else
        echo "    $nb — HAS OUTPUTS. Run: jupyter nbconvert --ClearOutputPreprocessor.enabled=True --inplace $nb"
    fi
done
[ -z "$NB_WITH_OUTPUT" ] && echo "    No notebooks in PR."

echo ""
echo "========================================"
echo "Manual checks (human reviewer):"
echo "  [ ] PR description explains what and why"
echo "  [ ] config.py used for all paths (no hardcodes)"
echo "  [ ] No secrets or API keys in code"
echo "  [ ] Function signatures match established API"
echo "========================================"
