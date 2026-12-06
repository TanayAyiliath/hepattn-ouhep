#!/bin/bash
# CPU waiter (partition normal; never a login-node loop): exit 0 once FILE exists and matches the extended regex PATTERN.
# Polls every 120 s.  sbatch -J m_watch_<x> -t 2-00:00:00 -p normal ... scripts/mamba/watch_file.sh FILE PATTERN
FILE=$1; PAT=$2
while ! { [ -f "$FILE" ] && grep -qE "$PAT" "$FILE"; }; do sleep 120; done
echo "$(date '+%F %T') $FILE matches /$PAT/"; grep -nE "$PAT" "$FILE" | head -20
