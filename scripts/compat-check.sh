#!/usr/bin/env bash
set -euo pipefail

# Runs `nsh compat check` against the repository.
#
# On `release/v*` PRs (`STRICT_COMPAT=true`), `nsh compat check` runs directly
# and requires `nsh-api/` to be freshly recorded at the bumped release version.
#
# On regular PRs and pushes to `main` (where manifests remain at the last
# published version so `.github/release/update-pr.ts` derives the next release
# version from Conventional Commits), if `nsh compat check` fails solely
# because additive native APIs have not yet been assigned a new release version
# (`nsh-api-version-published` / `nsh-api-stale`), this stages a temporary copy
# at the next patch version and verifies full backward compatibility and crate
# packaging (`nsh compat record && nsh compat check`) against crates.io.

if [ "${STRICT_COMPAT:-false}" = "true" ]; then
  exec nsh compat check
fi

json_out="$(mktemp)"
stage_dir=""
cleanup() {
  rm -f "$json_out"
  if [ -n "$stage_dir" ] && [ -d "$stage_dir" ]; then
    rm -rf "$stage_dir"
  fi
}
trap cleanup EXIT

if nsh compat check --format json >"$json_out"; then
  echo "nsh compat check: OK"
  exit 0
fi

# Allow temp-stage verification ONLY when the sole failure is that the current
# manifest version is already published on crates.io and `nsh-api/` awaits the
# automated release PR. Any breaking API change, packaging error, or stale
# record on an unpublished version fails immediately.
if ! python3 - "$json_out" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as f:
    raw = f.read().strip()

if not raw:
    print("nsh compat check returned empty JSON output", file=sys.stderr)
    sys.exit(1)

data = json.loads(raw)
diags = data.get("diagnostics") or []
codes = [d.get("code") for d in diags]

allowed = {"nsh-api-stale", "nsh-api-version-published"}
if not diags or "nsh-api-version-published" not in codes or any(c not in allowed for c in codes):
    for d in diags:
        print(f"error [{d.get('code')}]: {d.get('message')}", file=sys.stderr)
    sys.exit(1)
PY
then
  exit 1
fi

stage_dir="$(mktemp -d "${RUNNER_TEMP:-/tmp}/nsh-compat-stage.XXXXXX")"
cp -R Cargo.toml nsh.json LICENSE README.md ext src nsh-api "$stage_dir/"

python3 - "$stage_dir/Cargo.toml" <<'PY'
import re
import sys

path = sys.argv[1]
with open(path, encoding="utf-8") as f:
    lines = f.read().splitlines(keepends=True)

in_package = False
updated = False
out = []
for line in lines:
    stripped = line.strip()
    if stripped.startswith("[["):
        in_package = False
    elif stripped.startswith("["):
        in_package = stripped.split("#", 1)[0].strip() == "[package]"
    elif in_package and not updated:
        m = re.match(r'^(\s*version\s*=\s*")(\d+)\.(\d+)\.(\d+)([^"]*)(".*)$', line)
        if m:
            next_patch = int(m.group(4)) + 1
            next_ver = f"{m.group(2)}.{m.group(3)}.{next_patch}"
            line = f"{m.group(1)}{next_ver}{m.group(6)}\n"
            updated = True
            print(f"compat-check: verifying unreleased additive API in temp stage at {next_ver}")
    out.append(line)

if not updated:
    print("compat-check: failed to locate [package].version in Cargo.toml", file=sys.stderr)
    sys.exit(1)

with open(path, "w", encoding="utf-8") as f:
    f.writelines(out)
PY

(cd "$stage_dir" && nsh compat record && nsh compat check)
