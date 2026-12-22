#!/usr/bin/env bash
# Used by the daily workflow: commit and push data/ and README.md if they changed.
set -euo pipefail
git add data README.md
if git diff --cached --quiet; then
  echo "Nothing new"
  exit 0
fi
git config user.name "darren7753"
git config user.email "101574668+darren7753@users.noreply.github.com"
# The Google Play Store shows reviews about 24 hours late, so this is the last full day.
git commit -m "data: $1, complete up to $(TZ=Asia/Jakarta date -d '2 days ago' +%F)"
git pull -q --rebase # someone may have pushed while this job was running
git push
