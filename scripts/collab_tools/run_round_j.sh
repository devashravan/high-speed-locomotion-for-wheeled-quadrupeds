cd "/d/inter iit/collab/tools"
G="vg=5.0:5.6,smw=0.3:0.6"; E="ev=5.0:5.6,evo=1"; B="D:/inter iit/collab/sub_m15/m15_3598/final.pt"
S="agfk=0.14,agrt=0.03,fc=-0.04,rc=0.01"
LD_SEEDS="0 1" LD_DELAY="0 10 20" LD_JOBS=2 "/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe" local_dash.py "$B" \
 "j1@$S,agft=-0.05,$E,$G" "j2@$S,agft=0.05,$E,$G" "j3@$S,agrk=-0.05,$E,$G" "j4@$S,ft=0.02,$E,$G" "j5@$S,ft=-0.02,$E,$G" \
 "j6@agfk=0.18,agrt=0.03,fc=-0.05,rc=0.01,agft=-0.05,$E,$G" "j7@agfk=0.14,agrt=0.03,fc=-0.04,rc=0.02,$E,$G" \
 > local_dash_j.txt 2>&1
