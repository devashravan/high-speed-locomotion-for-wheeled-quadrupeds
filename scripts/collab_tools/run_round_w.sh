cd "/d/inter iit/collab/tools"
G="vg=5.0:5.6,smw=0.3:0.6"; E="ev=5.0:5.6,evo=1"; B="D:/inter iit/collab/sub_m15/m15_3598/final.pt"
C4="cmap=6:0/7:0.45/8:0,cmg=1"
LD_SEEDS="0 1 2 3 4 5" LD_DELAY="0 10 20" LD_JOBS=2 "/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe" local_dash.py "$B" "m15@id" \
 "v2@agfk=0.14,agrt=0.03,agrk=-0.05,fc=-0.05,rc=0.01,$C4,$E,$G" "w1@agfk=0.16,agrt=0.03,agrk=-0.05,fc=-0.05,rc=0.01,$C4,$E,$G" \
 "w2@agfk=0.14,agrt=0.05,agrk=-0.05,fc=-0.05,rc=0.01,$C4,$E,$G" "w3@agfk=0.14,agrt=0.03,agrk=-0.05,fc=-0.05,rc=0.01,cmap=6:0/7:0.55/8:0,cmg=1,$E,$G" \
 > local_dash_w.txt 2>&1
