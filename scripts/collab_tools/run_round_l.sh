cd "/d/inter iit/collab/tools"
G="vg=5.0:5.6,smw=0.3:0.6"; E="ev=5.0:5.6,evo=1"; B="D:/inter iit/collab/sub_m15/m15_3598/final.pt"
S="agfk=0.14,agrt=0.03,fc=-0.04,rc=0.01"; C3="cmap=6:0/7:0.3/8:0"; C4="cmap=6:0/7:0.45/8:0"
LD_SEEDS="0 1" LD_DELAY="0 10 20" LD_JOBS=2 "/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe" local_dash.py "$B" \
 "l1@$S,$C3,pp=0.03,$E,$G" "l2@$S,$C4,$E,$G" "l3@agfk=0.14,agrt=0.03,fc=-0.05,rc=0.01,$C4,$E,$G" "l4@$S,$C3,fw=0.5,rw=0.5,$E,$G" \
 "l5@agfk=0.12,agrt=0.03,fc=-0.04,rc=0.01,$C3,$E,$G" "l6@$C3,$E,$G" "l7@cmap=6:0/7:0.6/8:0,$E,$G" \
 > local_dash_l.txt 2>&1
