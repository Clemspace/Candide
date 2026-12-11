#!/usr/bin/env bash
# Pre-release check: nothing from the closed corpus is tracked. Prints what to inspect;
# exits 1 if a forbidden pattern is tracked.
set -u
cd "$(git rev-parse --show-toplevel)"
bad=$(git ls-files | grep -E '\.passages\.jsonl$|pairs\.(val|train|unseen)[^/]*\.jsonl$|/extracted[^/]*/|\.txt\.gz$' || true)
if [ -n "$bad" ]; then echo "FORBIDDEN files tracked:"; echo "$bad"; status=1; else status=0; fi
echo "--- tracked files over 1 MB (inspect: no corpus text should be among them)"
git ls-files -z | xargs -0 du -k 2>/dev/null | awk '$1 > 1024 {print $1 " KB\t" $2}' | sort -rn
echo "--- history: files ever committed matching the forbidden patterns"
git log --all --name-only --pretty=format: | sort -u | grep -E '\.passages\.jsonl$|pairs\.(val|train|unseen)' || echo "none"
exit $status
