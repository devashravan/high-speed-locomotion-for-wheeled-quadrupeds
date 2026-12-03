cd "/d/inter iit/collab/tools"
G="vg=5.0:5.6,smw=0.3:0.6"; E="ev=5.0:5.6,evo=1"; B="D:/inter iit/collab/sub_m15/m15_3598/final.pt"
C3="cmap=6:0/7:0.3/8:0"; C4="cmap=6:0/7:0.45/8:0"
LD_SEEDS="0 1 2 3 4 5" LD_DELAY="0 10" LD_JOBS=2 "/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe" local_dash.py "$B" "m15@id" \
 "r1@agfk=0.14,agrt=0.03,agrk=-0.05,fc=-0.05,rc=0.01,$C3,$E,$G" "r2@agfk=0.14,agrt=0.03,agrk=-0.08,fc=-0.05,rc=0.01,$C3,$E,$G" \
 "r3@agfk=0.14,agrt=0.03,agrk=-0.05,fc=-0.05,rc=0.01,$C4,$E,$G" "r4@agfk=0.14,agrt=0.05,agrk=-0.05,fc=-0.05,rc=0.01,$C3,$E,$G" \
 "r5@agfk=0.14,agrt=0.03,agrk=-0.05,fc=-0.04,rc=0.01,$E,$G" > local_dash_r.txt 2>&1
