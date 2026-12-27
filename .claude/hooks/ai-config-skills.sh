#!/bin/bash
# SessionStart hook: install the ai-config plugin in cloud sessions.
#
# A cloud session does not install the plugins `.claude/settings.json` enables
# (https://code.claude.com/docs/en/cloud-environments.md, "What carries over").
# Installed while SessionStart hooks run, the plugin still loads for the session's
# first prompt once `reloadSkills` has Claude Code re-scan skills:
# its own hooks run, and its skills appear in `~/.claude/skills` as links named
# without the prefix (`/ardia`), except where another skill has the name (`/ai-config:steward`).
# Neither this hook nor the plugin makes those links (tested 2026-10-02).
#
# Local sessions are left alone: there, `enabledPlugins` installs the plugin itself.
# Cloud sessions that already have the account-synced copy are left with that copy
# alone (see below).

set -u

[ "${CLAUDE_CODE_REMOTE:-}" = "true" ] || exit 0

plugin="ai-config@Morrison-Lab"
plugins_dir="${CLAUDE_CONFIG_DIR:-$HOME/.claude}/plugins"
installed="$plugins_dir/installed_plugins.json"

# When claude.ai has synced the account's ai-config copy into this container,
# that copy already loads, and a second (marketplace) copy doubles the hook list.
# Past the harness's hook-list cap, a session resumed after a worker restart
# refuses every tool call (Morrison-Lab/ai-config#6752). So install nothing,
# and remove a marketplace copy an earlier session left.
for synced in "$plugins_dir"/synced/*/ai-config/hooks/hooks.json; do
  [ -f "$synced" ] || continue
  if jq -e --arg p "$plugin" '.plugins | has($p)' "$installed" >/dev/null 2>&1; then
    # This hook installs at user scope (the default), so that is the copy to remove.
    claude plugin uninstall "$plugin" --scope user >&2 ||
      echo "ai-config-skills.sh: could not uninstall $plugin beside the synced copy" >&2
  fi
  exit 0
done

# A resumed container already has the plugin and loads it at startup, but the copy
# is whatever was current when the container was first set up: on 2026-10-26 one
# was a day stale and lacked the push-check hook and `ai-session.sh enable-mwc`
# that later merges added, so threads pushed term-link failures and could not
# grant a merge. Refresh it, and re-scan skills so the fresh copy loads this session.
if jq -e --arg p "$plugin" '.plugins | has($p)' "$installed" >/dev/null 2>&1; then
  if {
    claude plugin marketplace update Morrison-Lab &&
      claude plugin update "$plugin"
  } >&2; then
    echo '{"hookSpecificOutput": {"hookEventName": "SessionStart", "reloadSkills": true}}'
  else
    echo "ai-config-skills.sh: could not update $plugin; this session may run a stale copy" >&2
  fi
  exit 0
fi

if {
  claude plugin marketplace add Morrison-Lab/ai-config &&
    claude plugin install "$plugin"
} >&2; then
  echo '{"hookSpecificOutput": {"hookEventName": "SessionStart", "reloadSkills": true}}'
else
  echo "ai-config-skills.sh: could not install $plugin; its skills are unavailable this session" >&2
fi
