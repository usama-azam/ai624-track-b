#!/bin/bash
# Saves the Week 3 work (17 Dec 2026) on its own branch and uploads it to GitHub. Nothing is deleted;
# "main" is not changed. The two camera photos from the B2 test are left out on purpose.
STEPS_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$(dirname "$STEPS_DIR")" || exit 1
BRANCH=week3-b1-live-fix
fail() { echo; echo "STEP FAILED: $1"; echo; read -r -p "Press Enter to close this window. " _; exit 1; }

rm -f .git/index.lock
if [ -z "$(git config user.name)" ]; then
  read -r -p "Your name (shown on the commit): " N; git config user.name "$N"
fi
if [ -z "$(git config user.email)" ]; then
  read -r -p "Your GitHub email: " E; git config user.email "$E"
fi

CUR="$(git rev-parse --abbrev-ref HEAD)"
if [ "$CUR" != "$BRANCH" ]; then
  git checkout -b "$BRANCH" 2>/dev/null || git checkout "$BRANCH" || fail "could not switch to branch $BRANCH"
fi

git add -A || fail "git add"
git reset -q -- B2_learned_compression/results/b2_device_frame.png B2_learned_compression/results/b2_progressive_201121.png

if git diff --cached --quiet; then
  echo "Nothing new to save; going straight to the upload."
else
  git commit -q -F - <<'MSG' || fail "git commit"
Week 3 B1 (2026-12-17): axis map fix, intensity normalisation, live results

- config.h: IMU axis map corrected to {2,3,-1}/{3,2,1}; the old map was a quarter turn off for the
  hold used live (42 recordings: 8/42 -> 38/42 with wide_norm_qat).
- b1_learner: blob version 2 with intensity normalisation in b1_preprocess (v1 blobs unchanged).
- New base model wide_norm_qat (deployed in model_blob.h) and pruned67_norm; train_base_robust.py.
- Tools: use_model.py, nano_dataset.py, teach_one.py, week3_*.py; live_demo.py --quick, SEG read-back;
  b1_serial.py pacing and retries for macOS; b2_viewer.py --gap-us.
- Results of 17 Dec on the board (device check, protocol timings, live run 172238, twist_cw re-teach,
  B2 device check) and README_B1 / PROJECT_HISTORY section 9.
- week3_steps/: double-click scripts for macOS.
Learning budget unchanged (175,104 B).
MSG
  echo "Saved: $(git log --oneline -1)"
fi

echo
echo "Uploading to GitHub. If it asks for a username and password: the password is a GitHub token,"
echo "not your normal password."
git push -u origin "$BRANCH" || fail "the upload was refused (see the message above)"
echo
echo "STEP OK"
echo "Open this page to ask your team to merge it:"
echo "  https://github.com/usama-azam/ai624-track-b/compare/main...$BRANCH"
echo; read -r -p "Press Enter to close this window. " _
