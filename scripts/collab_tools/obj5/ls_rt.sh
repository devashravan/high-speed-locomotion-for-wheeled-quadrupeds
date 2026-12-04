#!/usr/bin/env bash
cd "/d/inter iit/collab/obj5/rt_runs"
for a in */; do
  echo "$a: $(ls "$a" | tr '\n' ' ' | cut -c1-400)"
done
