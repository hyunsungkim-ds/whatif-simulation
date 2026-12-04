#!/usr/bin/env bash
# Point the fixed GitHub Pages address at the current tunnel URL.
#   tools/redirect.sh https://xxxx.trycloudflare.com
# Creates the public repo $REDIRECT_REPO (default ai618) on first use, writes index.html
# that forwards to the tunnel (query string kept, e.g. ?lang=en), and enables Pages.
# Needs `gh auth login` once on this machine.
set -euo pipefail

GH="${GH:-/shared/dhyeonk/tools/gh/bin/gh}"
NAME="${REDIRECT_REPO:-ai618}"
TARGET="${1:?usage: tools/redirect.sh <tunnel URL>}"
[[ "$TARGET" =~ ^https://[a-z0-9.-]+/?$ ]] || { echo "Not a plain https URL: $TARGET" >&2; exit 2; }
TARGET="${TARGET%/}/"

OWNER="$("$GH" api user -q .login)"
REPO="$OWNER/$NAME"
if ! "$GH" repo view "$REPO" >/dev/null 2>&1; then
  "$GH" repo create "$REPO" --public --description "AI618 Team 3 user study link" >/dev/null
fi

PAGE="<!doctype html>
<html lang=\"ko\">
<head>
<meta charset=\"utf-8\">
<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">
<meta name=\"robots\" content=\"noindex\">
<title>AI618. Team 3 Project</title>
<meta http-equiv=\"refresh\" content=\"0; url=$TARGET\">
<script>location.replace(\"$TARGET\" + location.search + location.hash);</script>
</head>
<body style=\"margin:40px;font-family:system-ui,sans-serif;color:#111\"><a href=\"$TARGET\">AI618. Team 3 Project</a></body>
</html>
"
CONTENT="$(printf '%s' "$PAGE" | base64 -w0)"
SHA="$("$GH" api "repos/$REPO/contents/index.html" -q .sha 2>/dev/null || true)"
MESSAGE="Point study link to $TARGET

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
"$GH" api -X PUT "repos/$REPO/contents/index.html" -f message="$MESSAGE" -f content="$CONTENT" \
  ${SHA:+-f sha="$SHA"} >/dev/null

if ! "$GH" api "repos/$REPO/pages" >/dev/null 2>&1; then
  BRANCH="$("$GH" api "repos/$REPO" -q .default_branch)"
  "$GH" api -X POST "repos/$REPO/pages" -f "source[branch]=$BRANCH" -f "source[path]=/" >/dev/null
fi
echo "https://$OWNER.github.io/$NAME/ -> $TARGET"
