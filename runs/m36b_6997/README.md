# m36b @6997: Tiger's parent

m36b, the repository's speed-line checkpoint, was screened at a wheel limit of 33–35 rad/s. Tiger
(`runs/tiger_7496/`) resumes from it, and `scripts/rl_ownfast/tiger_train.sh` reads it from this folder.

Files
- `model_6997.pt`: training checkpoint. md5 791829b6676ddb36c93d7eee0d02bda6
- `model_6997_jit.pt`: TorchScript policy (360 → 16). md5 93a950e3259a5c5dea34b78c78d58a54
- `deploy_w35.yaml`: deploy contract with the wheel limit at 35 rad/s (wheel action clip and `actuator.velocity_limit`).
  It is also `submission/deploy.yaml`.

Team evaluator with `deploy_w35.yaml` ("m36bw35"):
- robustness battery 143 / 150;
- speed ladder 40 / 44;
- flat 100 m in 18.31 s;
- 25 field grounds in 542.1 s.

`submission/CHANGES.md` compares it with Tiger.
