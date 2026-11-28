#!/usr/bin/env bash
# Local: script the wrapper with the new keys ON MARS (no torch on the laptop python) under another file name, so the
# running psearch batches keep their own tools/pwrap.py; one forward pass on random observations. -> tools/test_pwrap.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
python -m py_compile pwrap.py || exit 1
scp -q $K pwrap.py mars@10.61.0.192:claude_stab/tools/pwrap_test.py || exit 1
bash mars_cmd.sh 'cd claude_stab; P=$PWD/ckpt/pkg_p2_2160_c70/model_jit.pt; PY=$HOME/venvs/dhav/bin/python; export CUDA_VISIBLE_DEVICES=-1;
$PY tools/pwrap_test.py $P /tmp/claude_pw1.pt "pgf=0.9" 2>&1 | tail -4;
$PY tools/pwrap_test.py $P /tmp/claude_pw2.pt "pgf=0.7,pgr=0.8,rkc=0.9,fkc=1.1" 2>&1 | tail -3;
$PY -c "
import torch
a = torch.jit.load(\"$P\"); b = torch.jit.load(\"/tmp/claude_pw1.pt\"); c = torch.jit.load(\"/tmp/claude_pw2.pt\")
x = torch.randn(4, 360) * 0.1
print(\"max |pw1 - base|:\", float((a(x) - b(x)).abs().max()), \" max |pw2 - base|:\", float((a(x) - c(x)).abs().max()))
x0 = torch.zeros(2, 360)
print(\"at the zero observation: pw1 - base\", float((a(x0) - b(x0)).abs().max()))
" 2>&1 | tail -3; rm -f /tmp/claude_pw1.pt /tmp/claude_pw2.pt' > test_pwrap.txt 2>&1
cat test_pwrap.txt
echo TEST_DONE
