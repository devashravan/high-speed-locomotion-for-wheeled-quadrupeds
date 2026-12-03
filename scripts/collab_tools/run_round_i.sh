cd "/d/inter iit/collab/tools"
G="vg=5.0:5.6,smw=0.3:0.6"; E="ev=5.0:5.6,evo=1"; B="D:/inter iit/collab/sub_m15/m15_3598/final.pt"
LD_SEEDS="0 1" LD_DELAY="0 10 20" LD_JOBS=2 "/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe" local_dash.py "$B" \
 "i1@agfk=0.14,agrt=0.03,fc=-0.04,$E,$G" "i2@agfk=0.16,agrt=0.03,fc=-0.05,$E,$G" "i3@agfk=0.14,agrt=0.05,fc=-0.04,$E,$G" \
 "i4@agfk=0.12,agrt=0.03,fc=-0.04,$E,$G" "i5@agfk=0.14,agrt=0.03,fc=-0.04,rc=0.01,$E,$G" "i6@agfk=0.12,agrt=0.03,fc=-0.03,ld=0.05,$E,$G" \
 > local_dash_i.txt 2>&1
