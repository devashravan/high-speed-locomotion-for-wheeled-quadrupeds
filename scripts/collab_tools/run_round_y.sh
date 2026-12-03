cd "/d/inter iit/collab/tools"
G="vg=5.0:5.6,smw=0.3:0.6"; E="ev=5.0:5.6,evo=1"; B="D:/inter iit/collab/m16/students/m16b_3907_jit.pt"
C3="cmap=6:0/7:0.3/8:0,cmg=1"; C4="cmap=6:0/7:0.45/8:0,cmg=1"
LD_SEEDS="0 1" LD_DELAY="0 10" LD_JOBS=2 "/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe" local_dash.py "$B" \
 "y1@agfk=0.06,fc=-0.04,rc=0.01,$C4,$E,$G" "y2@agfk=0.04,fc=-0.03,rc=0.01,$C4,$E,$G" "y3@agfk=0.06,fc=-0.03,rc=0.02,$C4,$E,$G" \
 "y4@fc=-0.03,rc=0.01,$C4,$E,$G" "y5@agfk=0.06,fc=-0.03,rc=0.01,$C3,$E,$G" \
 > local_dash_y.txt 2>&1
