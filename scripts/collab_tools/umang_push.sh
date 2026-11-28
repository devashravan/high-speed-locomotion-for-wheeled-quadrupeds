#!/usr/bin/env bash
# Copy the teammate's a10_200 package to Mars as ckpt/pkg_umang_a10 (model_jit.pt + params).
S="D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/runs/umang_a10/a10_200"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
ssh $K mars@10.61.0.192 "mkdir -p claude_stab/ckpt/pkg_umang_a10"
scp $K "$S/model_200_jit.pt" mars@10.61.0.192:claude_stab/ckpt/pkg_umang_a10/model_jit.pt
scp -r $K "$S/params" mars@10.61.0.192:claude_stab/ckpt/pkg_umang_a10/
ssh $K mars@10.61.0.192 "ls -la claude_stab/ckpt/pkg_umang_a10 claude_stab/ckpt/pkg_umang_a10/params"
