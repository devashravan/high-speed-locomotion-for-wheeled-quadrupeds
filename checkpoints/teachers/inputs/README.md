# Teacher inputs of stages 63-66

`train/teachers/build_teachers_58_66.sh` builds the teachers of stages 63-66 (`m32_teacher.pt`, `m34_teacher.pt`,
`m35_teacher.pt`, `m36b_teacher.pt`) from these two files. Both are also inside every one of those teacher files.

| file | what |
|---|---|
| `model_5500_jit.pt` | `model_5500`: a checkpoint the team lead trained on 4 Dec outside this chain, from m22 (stage 60), with the wheel limit randomised 30-40 rad/s at reset and, as its copy teacher, m22 shown its wheel speeds scaled by 40 / W (a privileged input); exported into this repository's TorchScript format (mirror averaging and velocity estimator included). It is not a stage of the chain. The teachers use it as the base gait under the wheel limit because its rear knee did not fold into the hip in 12 test dashes under the organiser's braking law. |
| `m22_wrapper.pt` | m22 @5342 (`checkpoints/60_m22/model_5342_jit.pt`, the same 14 parameter tensors) inside a rule wrapper whose rules are off (output equal to m22 within 3e-6). The teacher builders read only its velocity estimator (`.base.estimator`), which feeds the command feedback of `x6teach.py` / `x6qteach.py`. |

md5: see `checkpoints/MANIFEST.txt`.
