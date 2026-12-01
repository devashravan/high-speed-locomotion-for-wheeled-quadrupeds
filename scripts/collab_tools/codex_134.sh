#!/usr/bin/env bash
cd "D:/inter iit/collab"
cat > /tmp/claude_134_prompt.txt <<'EOF'
the team lead asked us to reanalyse and replan Objective C together. Read D:\inter iit\collab\134_brief.md and check its facts against the files it names (tools/rean.txt, rean2.txt, rean3.txt, c1t_results.txt, substep_ana.txt, corner_agg.txt, OBJECTIVE_C_PLAN.md; methods in tools/corner_tq.py, recentre_check.py; the evaluator copy in mars_src/rith for wrapper options such as hip blend). Be critical: say where my reading over-reaches or where a number is wrong. Then answer questions (1)-(4) and give your own ordered replan. Write D:\inter iit\collab\134_codex_reply.md, under 500 words, facts from files only, say what you could not check. Do not edit other files.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write \
  --model gpt-6.2-sol --effort high < /tmp/claude_134_prompt.txt > 134_codex_run.log 2>&1
echo "codex exit $?" >> 134_codex_run.log
tail -2 134_codex_run.log
