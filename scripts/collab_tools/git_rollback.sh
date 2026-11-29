#!/usr/bin/env bash
# Local (29 Nov; the team lead: "Yes, roll it back"): put origin/tg-teacher-wip back to 3c7e442, where it was before my five
# pushes. --force-with-lease only succeeds if the remote branch is still at my last push (1dd98dd), so nobody else's
# work can be overwritten. The local branch keeps all commits. Log: tools/git_rollback.txt
cd "D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds"
{
  git fetch origin tg-teacher-wip 2>&1 | tail -2
  echo "remote before: $(git rev-parse --short origin/tg-teacher-wip)"
  git push --force-with-lease=tg-teacher-wip:1dd98dd origin 3c7e442:refs/heads/tg-teacher-wip 2>&1 | tail -4
  git fetch origin tg-teacher-wip 2>&1 | tail -1
  echo "remote after:  $(git rev-parse --short origin/tg-teacher-wip)"
  echo "local branch:  $(git rev-parse --short tg-teacher-wip)  ($(git rev-list --count origin/tg-teacher-wip..tg-teacher-wip) commits kept locally only)"
} 2>&1 | tee "D:/inter iit/collab/tools/git_rollback.txt"
echo ROLLBACK_DONE
