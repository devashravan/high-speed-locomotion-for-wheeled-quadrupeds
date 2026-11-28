#!/usr/bin/env bash
# Local chain (28 Nov, base p1 @2080): mid / low speed posture TEACHER "m3" = p1 @2080 + [below command 4: front calf
# +0.10, front thigh -0.05, front hips out 0.03] + [commands 3.5-5.5: hips out front 0.04 / rear 0.02]. No training.
#  1. posture over commands 1-5 (msearch m3: id and the teacher)        -> tools/ms_m3.txt
#  2. build the teacher package on Mars (ckpt/pkg_ps_m3) and run the full check against e6-style gates:
#     posture at 3 / 5 / 7 (+ delay, payload), sprint turn, battery x 3 + obstacle wheel gap   -> s_gate outputs
cd "D:/inter iit/collab/tools"
SPEC="gate=0.5:1,gout=3.5:4.5,fc=0.10,ft=-0.05,fh=0.03+gate=3.5:4,gout=5:5.5,fh=0.04,rh=0.02"
XT_MS_CMDS='0.5 1 2 3 3.5 4 4.5 5 6' bash msearch.sh m3 "id@" "m3@$SPEC"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
scp -q $K mars_mkt.sh mars@10.61.0.192:claude_stab/tools/mkt.sh || exit 1
bash mars_cmd.sh "cd claude_stab && bash tools/mkt.sh m3 pkg_p1_2080_c70 '$SPEC'" | tail -3
bash s_gate.sh t_m3 pkg_ps_m3
echo POST_STEP6_DONE
