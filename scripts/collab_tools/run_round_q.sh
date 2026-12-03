cd "/d/inter iit/collab/tools"
G="vg=5.0:5.6,smw=0.3:0.6"; E="ev=5.0:5.6,evo=1"; B="D:/inter iit/collab/sub_m15/m15_3598/final.pt"
C3="cmap=6:0/7:0.3/8:0"; C4="cmap=6:0/7:0.45/8:0"
LD_SEEDS="0 1" LD_DELAY="0 10 20" LD_JOBS=2 "/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe" local_dash.py "$B" \
 "q1@agfk=0.14,agrt=0.03,fc=-0.05,rc=0.01,$C3,$E,$G" "q2@agfk=0.14,agrt=0.03,fc=-0.06,rc=0.01,$C4,$E,$G" \
 "q3@agfk=0.16,agrt=0.03,fc=-0.05,rc=0.01,$C4,$E,$G" "q4@agfk=0.14,agrt=0.03,fc=-0.05,rc=0.02,$C4,$E,$G" \
 "q5@agfk=0.14,agrt=0.03,agrk=-0.05,fc=-0.05,rc=0.01,$C4,$E,$G" "q6@agfk=0.14,agrt=0.05,fc=-0.05,rc=0.01,$C4,$E,$G" \
 > local_dash_q.txt 2>&1
