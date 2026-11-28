#!/usr/bin/env bash
# Local chain (28 Nov, base = p1 @2080): 1) battery with limit logging for p1 @2080 (3 noise seeds), 2) first
# mid / low speed posture probes (wrappers on p1, no training), 3) fetch the battery tables.
cd "D:/inter iit/collab/tools"
bash v3p.sh start
bash msearch.sh m1 "id@" "h2@gate=3.5:4,gout=5:5.5,fh=0.02,rh=0.02" "h4f@gate=3.5:4,gout=5:5.5,fh=0.04,rh=0.02" "nd1@gate=0.5:1,gout=4:4.5,kpf=3,dead=0.017,emax=0.03" "nd2@gate=0.5:1,gout=3.5:4.5,fc=0.08,ft=-0.04"
bash v3p.sh fetch
echo POST_STEP5_DONE
