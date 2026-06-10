#!/usr/bin/env bash
#
# Create a GitHub repository and push this project to it using the GitHub CLI.
# Run from the project root (the directory containing train_span.py and scn/).
#
#   chmod +x setup_github.sh
#   ./setup_github.sh
#
set -euo pipefail

# ------------------------------- Configuration -------------------------------
REPO_NAME="Span-Consistency-Network"
VISIBILITY="public"         # private | public | internal
DESCRIPTION="Span-Consistency Network with Cross-Marker Attention for Conspiracy Marker Extraction (CredenceAI, SemEval-2026 Task 10)"
DEFAULT_BRANCH="main"
COMMIT_MESSAGE="Initial commit: modular Span-Consistency Network for conspiracy marker extraction"
INCLUDE_DATA=true           # set false to gitignore the rehydrated data/*.jsonl datasets
# -----------------------------------------------------------------------------

info() { printf '\033[1;34m==>\033[0m %s\n' "$1"; }
warn() { printf '\033[1;33mWARN:\033[0m %s\n' "$1"; }
die()  { printf '\033[1;31mERROR:\033[0m %s\n' "$1" >&2; exit 1; }

# 1. Preconditions
command -v git >/dev/null 2>&1 || die "git is not installed."
command -v gh  >/dev/null 2>&1 || die "GitHub CLI (gh) is not installed: https://cli.github.com"
gh auth status >/dev/null 2>&1 || die "Not logged in to gh. Run: gh auth login"
[ -d scn ] && [ -f scripts/train_span.py ] || \
  die "Run this from the project root (where scn/ and scripts/train_span.py live)."

# 2. .gitignore
info "Writing .gitignore"
cat > .gitignore <<'EOF'
# Python
__pycache__/
*.py[cod]
*.egg-info/
.ipynb_checkpoints/
.venv/
venv/

# Model checkpoints and training outputs
*.pt
*.pth
*.bin
*.safetensors

# OS / editor cruft
.DS_Store
*.swp
EOF

if [ "$INCLUDE_DATA" != "true" ]; then
  cat >> .gitignore <<'EOF'

# Rehydrated datasets: large, and may fall under the SemEval task's
# data-sharing terms. Set INCLUDE_DATA=true in this script to commit them.
data/train_rehydrated.jsonl
data/test_rehydrated.jsonl
EOF
  warn "Rehydrated datasets are gitignored (INCLUDE_DATA=false). Edit the script to include them."
fi

# 3. Initialize the repo if needed, then resolve the branch name
if [ ! -d .git ]; then
  info "Initializing git repository on branch '$DEFAULT_BRANCH'"
  git init -b "$DEFAULT_BRANCH" >/dev/null
else
  info "Existing git repository detected"
fi
BRANCH="$(git symbolic-ref --short HEAD 2>/dev/null || echo "$DEFAULT_BRANCH")"

# 4. Derive commit identity from the logged-in GitHub account
info "Reading identity from the logged-in GitHub account"
LOGIN="$(gh api user --jq '.login' 2>/dev/null || true)"
if [ -n "$LOGIN" ]; then
  UID_NUM="$(gh api user --jq '.id' 2>/dev/null || true)"
  GH_NAME="$(gh api user --jq '.name // empty' 2>/dev/null || true)"
  GH_EMAIL="$(gh api user --jq '.email // empty' 2>/dev/null || true)"
  [ -n "$GH_NAME" ]  || GH_NAME="$LOGIN"
  # If the email is hidden on GitHub, use the privacy-preserving noreply address
  # so commits still attribute to the account without exposing a real address.
  [ -n "$GH_EMAIL" ] || GH_EMAIL="${UID_NUM}+${LOGIN}@users.noreply.github.com"
  git config user.name  "$GH_NAME"
  git config user.email "$GH_EMAIL"
  info "Commit identity: $GH_NAME <$GH_EMAIL>"
else
  warn "Couldn't read GitHub user (token may lack the 'read:user' scope); using existing git config."
fi

# 5. Stage and commit
info "Staging files"
git add -A
if git diff --cached --quiet; then
  warn "Nothing new to commit."
else
  git commit -m "$COMMIT_MESSAGE" >/dev/null
  info "Created commit on '$BRANCH'"
fi

# 6. Create the remote and push (or push to an existing origin)
if git remote get-url origin >/dev/null 2>&1; then
  info "Remote 'origin' already exists; pushing '$BRANCH'"
  git push -u origin "$BRANCH"
else
  info "Creating $VISIBILITY GitHub repo '$REPO_NAME' and pushing"
  gh repo create "$REPO_NAME" \
    --"$VISIBILITY" \
    --source=. \
    --remote=origin \
    --description "$DESCRIPTION" \
    --push
fi

info "Done. Repository URL:"
gh repo view "$REPO_NAME" --json url --jq .url 2>/dev/null || true
