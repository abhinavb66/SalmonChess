#!/bin/bash
#PostToolUse hook: keeps brain/index.md a list of every note in brain/.
set -euo pipefail
export LC_ALL=C     #the same order on every machine

#settings.json can only name the tools, so calls unrelated to the brain stop here
case "$(cat)" in *brain*) ;; *) exit 0 ;; esac

cd "$CLAUDE_PROJECT_DIR"
[ -d brain ] || exit 0

index=$(printf '# Brain\n\n'
        find brain -name '*.md' ! -path brain/index.md | sort | sed 's|^brain/\(.*\)\.md$|- [[\1]]|')
if [ "$index" != "$(cat brain/index.md 2>/dev/null)" ]; then
    printf '%s\n' "$index" > brain/index.md
fi
