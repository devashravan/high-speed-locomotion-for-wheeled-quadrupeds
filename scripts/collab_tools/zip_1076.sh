#!/usr/bin/env bash
cd "D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/runs"
rm -f b1d_1076_c70.zip
python -m zipfile -c b1d_1076_c70.zip b1d_1076_c70
python -m zipfile -l b1d_1076_c70.zip
ls -la b1d_1076_c70.zip
