cd "/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/analysis/speed_limit"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
until grep -q "free-rolling done" "C:/Users/acer/AppData/Local/Temp/claude/0174291428ee66e6/ff621a70-5d03-44bd-a067-e0b7e04d9f1d/tasks/bzkisisj2.output" 2>/dev/null; do sleep 30; done
for w in 40 35 34 33; do "$PY" -W ignore vmax_math.py --leg-curve measured_flip --wheel-w $w --workers 10 --speeds 8.0 8.25 8.5 8.75 9.0 9.5 10.0 --save results/obj5/vmax_hi_w$w.json > results/obj5/vmax_hi_w$w.txt 2>&1; echo "W $w high: $(grep 'TOP SPEED' results/obj5/vmax_hi_w$w.txt)"; done
"$PY" -W ignore vmax_math.py --leg-curve linear --wheel-w 34 --workers 10 --speeds 6.0 6.5 6.75 7.0 7.25 7.5 --save results/obj5/vmax_lin_w34.json > results/obj5/vmax_lin_w34.txt 2>&1; echo "linear W34: $(grep 'TOP SPEED' results/obj5/vmax_lin_w34.txt)"
