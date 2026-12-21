#!/bin/bash
# Quick visual diff of redacted vs enriched transcripts.
# Shows ONLY the bullets that changed, with stacked before / after.
# Usage: show_enrich_diff.sh <meeting_dir> [--all]
#   default: only changed bullets, colorized
#   --all:   open full files side-by-side in vimdiff

set -e
DIR="${1:-$PWD}"
MODE="${2:-changed}"
RED="$DIR/transcript.redacted.md"
ENR="$DIR/transcript.enriched.md"
[ -f "$RED" ] || { echo "missing: $RED" >&2; exit 1; }
[ -f "$ENR" ] || { echo "missing: $ENR" >&2; exit 1; }

if [ "$MODE" = "--all" ] || [ "$MODE" = "all" ]; then
  exec vimdiff "$RED" "$ENR"
fi

# Extract `[HH:MM:SS]<TAB>text`
norm() {
  grep -E '^- \[' "$1" | sed -E 's/^- \[([0-9:]+)\] /\1\t/'
}

RED_TSV=$(mktemp)
ENR_TSV=$(mktemp)
trap 'rm -f $RED_TSV $ENR_TSV' EXIT
norm "$RED" | sort -u > "$RED_TSV"
norm "$ENR" | sort -u > "$ENR_TSV"

RW=$(awk -F'\t' '{print $2}' "$RED_TSV" | wc -w)
EW=$(awk -F'\t' '{print $2}' "$ENR_TSV" | wc -w)
RB=$(wc -l < "$RED_TSV")
EB=$(wc -l < "$ENR_TSV")
DELTA=$(awk "BEGIN{printf \"%+.1f\", ($EW/$RW)*100-100}")

{
printf '\033[1;36m%s\033[0m\n' "═══ $(basename $DIR) ═══"
printf 'redacted: \033[33m%d\033[0m bullets, \033[33m%d\033[0m words\n' "$RB" "$RW"
printf 'enriched: \033[33m%d\033[0m bullets, \033[33m%d\033[0m words   (\033[32m%s%%\033[0m word delta)\n' "$EB" "$EW" "$DELTA"
printf '\033[2mlegend: \033[31m- redacted\033[0m \033[2m| \033[32m+ enriched\033[0m \033[2m| ≠ rewritten | + added | - removed\033[0m\n\n'

# Join by timestamp; show only when text differs.
join -t $'\t' -a 1 -a 2 -e '∅' -o '0,1.2,2.2' "$RED_TSV" "$ENR_TSV" | \
  awk -F'\t' '
    BEGIN { changed=0; only_red=0; only_enr=0 }
    $2 != $3 {
      if ($2 == "∅")      { only_enr++; printf "\033[1;32m[%s]  + added\033[0m\n  %s\n\n", $1, $3 }
      else if ($3 == "∅") { only_red++; printf "\033[1;31m[%s]  - removed\033[0m\n  %s\n\n", $1, $2 }
      else {
        changed++
        printf "\033[1;33m[%s]  ≠ rewritten\033[0m\n  \033[31m- %s\033[0m\n  \033[32m+ %s\033[0m\n\n", $1, $2, $3
      }
    }
    END {
      printf "\033[1;36m── summary ──\033[0m\n"
      printf "rewritten:        \033[33m%d\033[0m bullets\n", changed
      printf "only in redacted: \033[31m%d\033[0m\n", only_red
      printf "only in enriched: \033[32m%d\033[0m\n", only_enr
    }
  '
} | less -R
