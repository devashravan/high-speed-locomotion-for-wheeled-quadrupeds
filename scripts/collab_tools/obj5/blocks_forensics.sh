#!/usr/bin/env bash
# Laptop: how do m34 @6399's block runs fail? Mars failures: W34 s3 (fell, unfinished), s6 (self-contact + fell), s8
# (self-contact); W33 s0 (self-contact, unfinished). Physics-rate logs on 10 cm blocks (zero5 blocks10 = dash cmd 7, 100 m,
# blocks 0.10 m). Plus m26 W34 s5 (its self-contact) for comparison.
cd "/d/inter iit/collab/obj5"
source rt_run.sh
export TAG=_blk
run subon m34_6399 34 0 6 --terrain blocks --terrain-height 0.10 & run subon m34_6399 34 0 8 --terrain blocks --terrain-height 0.10 & wait
run subon m34_6399 34 0 3 --terrain blocks --terrain-height 0.10 & run subon m34_6399 33 0 0 --terrain blocks --terrain-height 0.10 & wait
run subon m26 34 0 5 --terrain blocks --terrain-height 0.10 & wait
R=rt_runs
for d in m34_6399/subon_w34_l0_s6_blk m34_6399/subon_w34_l0_s8_blk m34_6399/subon_w34_l0_s3_blk m34_6399/subon_w33_l0_s0_blk m26/subon_w34_l0_s5_blk; do
  echo "== $d"
  python sc_pairs.py $R/$d | grep pairs
  grep -a "fell\|fall\|completed\|end reason\|contacts  \|distance" $R/$d/log.txt | head -5
done
python front_ext_scan.py | grep "_blk\|runs,"
echo BLKF_DONE
