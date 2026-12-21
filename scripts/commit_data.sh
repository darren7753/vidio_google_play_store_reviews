#!/usr/bin/env bash
# Used by the daily workflow: commit and push data/ if it changed.
set -euo pipefail
git add data
if git diff --cached --quiet; then
  echo "Nothing new"
  exit 0
fi
git config user.name "darren7753"
git config user.email "101574668+darren7753@users.noreply.github.com"
git commit -m "data: $1 $(TZ=Asia/Jakarta date +%F)"
git pull -q --rebase # someone may have pushed while this job was running
git push
