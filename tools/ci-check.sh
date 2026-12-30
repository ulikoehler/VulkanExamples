#!/bin/bash
# Run every example's check.py under lavapipe (Mesa CPU Vulkan driver).
# Mirrors tools/make-screenshots.sh conventions:
#   - check.py containing "subprocess" runs the app itself
#     (and handles xvfb-run itself where needed)
#   - otherwise the app is run first (--headless out.ppm when supported,
#     plain ./app under xvfb-run otherwise), then check.py verifies
#     the produced artifacts.
# Examples listed in tools/ci-skip.txt are skipped; see that file for
# reasons. Exits non-zero if any non-skipped check fails.
set -u
cd "$(dirname "$0")/.."
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json
SKIP=tools/ci-skip.txt
pass=0; fail=0; skip=0; failed=""

for d in p*/; do
    d=${d%/}
    [ -f "$d/check.py" ] || continue
    if grep -qE "^${d}([[:space:]]|$)" "$SKIP" 2>/dev/null; then
        skip=$((skip+1)); continue
    fi
    log="/tmp/ci-check-$d.log"
    if grep -q subprocess "$d/check.py"; then
        # p83's corpus verify alone takes ~25 min on lavapipe locally;
        # GH runners are slower, so keep generous headroom.
        if (cd "$d" && timeout 3600 python3 check.py >"$log" 2>&1); then
            pass=$((pass+1))
        else
            fail=$((fail+1)); failed="$failed $d"
            echo "FAIL: $d (log: $log)"
        fi
    else
        rm -f "$d"/*.ppm "$d"/*.png 2>/dev/null
        if grep -q '"--headless"' "$d/main.cpp"; then
            (cd "$d" && timeout 900 ./app --headless out.ppm \
                >"/tmp/ci-app-$d.log" 2>&1)
        else
            (cd "$d" && timeout 900 xvfb-run -a ./app \
                >"/tmp/ci-app-$d.log" 2>&1)
        fi
        if (cd "$d" && timeout 600 python3 check.py >"$log" 2>&1); then
            pass=$((pass+1))
        else
            fail=$((fail+1)); failed="$failed $d"
            echo "FAIL: $d (log: $log)"
        fi
    fi
done

echo "ci-check: pass=$pass fail=$fail skip=$skip"
for d in $failed; do
    echo "--- $d (check tail) ---"; tail -5 "/tmp/ci-check-$d.log"
    [ -f "/tmp/ci-app-$d.log" ] && \
        { echo "--- $d (app tail) ---"; tail -5 "/tmp/ci-app-$d.log"; }
done
[ "$fail" -eq 0 ]
