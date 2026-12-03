cd "/d/inter iit/collab/tools"
G="vg=5.0:5.6,smw=0.3:0.6"; E="ev=5.0:5.6,evo=1"; B="D:/inter iit/collab/m16/students/m16b_3907_jit.pt"
C3="cmap=6:0/7:0.3/8:0,cmg=1"; C4="cmap=6:0/7:0.45/8:0,cmg=1"
LD_SEEDS="0 1" LD_DELAY="0 10" LD_JOBS=2 "/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe" local_dash.py "$B" \
 "x1@agfk=0.08,agrk=-0.03,fc=-0.02,$C3,$E,$G" "x2@agfk=0.10,agrt=0.03,agrk=-0.05,fc=-0.03,rc=0.01,$C3,$E,$G" \
 "x3@$C4,$E,$G" "x4@agfk=0.06,fc=-0.02,rc=0.01,$C4,$E,$G" "x5@agfk=0.14,agrt=0.03,agrk=-0.05,fc=-0.05,rc=0.01,$C4,$E,$G" \
 > local_dash_x.txt 2>&1
