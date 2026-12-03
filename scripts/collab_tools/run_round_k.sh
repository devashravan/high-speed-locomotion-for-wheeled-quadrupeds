cd "/d/inter iit/collab/tools"
G="vg=5.0:5.6,smw=0.3:0.6"; E="ev=5.0:5.6,evo=1"; B="D:/inter iit/collab/sub_m15/m15_3598/final.pt"
S="agfk=0.14,agrt=0.03,fc=-0.04,rc=0.01"
LD_SEEDS="0 1" LD_DELAY="0 10 20" LD_JOBS=2 "/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe" local_dash.py "$B" \
 "k1@$S,ph=0.02,$E,$G" "k2@$S,ph=-0.02,$E,$G" "k3@$S,pp=0.03,$E,$G" "k4@$S,pp=-0.03,$E,$G" \
 "k5@$S,cmap=6:0/7:0.3/8:0,$E,$G" "k6@$S,cmap=6:0/7:0.6/8:0,$E,$G" "k7@$S,fw=1,rw=1,$E,$G" \
 > local_dash_k.txt 2>&1
