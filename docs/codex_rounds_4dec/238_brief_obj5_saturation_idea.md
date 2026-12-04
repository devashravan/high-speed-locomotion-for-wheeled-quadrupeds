# 238 — Objective 5: the team lead's idea (legs start because the wheels are maxed out, not because of a speed number)

Write `238_codex_reply.md`. Argue honestly: say where he is right, where it is risky, and how you would build it.
Planning only, no code edits outside `collab\`, no launches. Short.

## His words (4 Dec)
"why are we deciding a threshold that after this start using legs. why cant the model itself learn to realise now that
the speed commanded is large and it is not able to fulfil that, it sees if it is using its wheels as much as it can
(less than 35) and then if wheels are being used then it starts using legs to meet that speed. why us decide a
threshold. i think this will make it more robust to more sim2real gaps that might come later."

## Facts that bear on it
- m22 learned its own trigger: it ramps the stride once the wheel speed it observes reaches ~33-35 rad/s. Nobody set
  that number; the wheel max was 40 in every training episode, so an absolute wheel speed was a perfect cue. Proof of
  brittleness: wheel max 40 -> 35 / 34 / 33 gives peak 6.89 -> 4.52 / 3.91 / 3.34 m/s (12 seeds), no falls, it just
  never runs. With the gait recovered by scaling the wheel-speed inputs x1.122 it does 6.4-6.6: a policy that keyed on
  "wheels at their max" would have lost ~0.4 m/s, not 3.
- Our merged plan (237) keeps a number: the x1.122 fold is tuned for W 34, the range trained is 33-35, and step 3a is a
  hand rule "start the stride earlier".
- What the policy can see (50 Hz, 6 frames = 0.12 s, blind): command, wheel speeds, its own last wheel targets (so the
  wheel request = 0.5 x (target - speed)), joint states, gyro, gravity. Launch at W 40: wheels go 20.5 -> 33 rad/s in
  0.25 s (about 5 rad/s per 0.1 s) and then sit at 35-37. So "wheels still speeding up" vs "wheels flat while I ask
  for more" is visible inside the window (sensor noise on wheel speed +-0.5 rad/s). The policy has no memory beyond the
  window except through its own last actions (the stride already ramps that way).
- Under the new wheel, commands 3-4 m/s come out low (2.5 / 3.4): the wheels alone no longer reach them and the legs
  join too late. "Legs fill what the wheels cannot give" would cover this and the command-7 launch with one principle.
- Pipeline: copy stage (PPO + copy term toward a teacher; the trainer knows each env's wheel limit W, the student does
  not). Pure PPO fine-tunes in this project lost the gait and relearned over ~1000 updates; PPO under a full-weight
  copy term barely moves. xTerra: too much randomisation hurts. Team lead: speed loss as small as possible.

## Claude's position (argue with it)
1. He is right about the principle, and the collapse is the evidence. The trigger should be relative to what the
   wheels can give, not an absolute speed.
2. Way to get it without betting on pure RL: a teacher whose trigger is relative to each env's own W (privileged:
   k = 40 / W per env, or the stride ramp driven by "command minus what the wheels deliver"), and a W range wide enough
   in training that an absolute wheel speed no longer predicts the teacher (for example 31-38 or 30-40 instead of
   33-35). The student then has to learn the saturation cue (flat wheel speed under a high request, command not met).
   The fold stays only as the start point.
3. Proof it worked: held-out wheel limits never trained (for example 31, 32, 37, 38) and other gaps that lower what
   the wheels deliver (wheel torque x0.9, 10 kg payload, slope): the stride must still engage and the speed must
   degrade smoothly, not fall off a cliff.
4. Costs to measure, not assume: (a) a generalist over a wide W range may be slower at 33 / 34 / 35 than a specialist
   (it must first notice the plateau; a fixed threshold can start earlier); (b) false starts of the stride when wheels
   saturate for another reason (slope, blocked, braking); (c) more randomisation.
5. The organiser's plain route (PPO with W lowered per iteration, low copy weight) is the purest form of his idea;
   run it now as a real arm next to the teacher route instead of deferring it.

## Questions
A. Do you agree with 1-5? What would you change?
B. Best concrete form of the trigger for the teacher: per-env privileged scale, an explicit "deficit" rule (stride
   amplitude from command minus wheel rim speed, gated on wheel acceleration), or something else? Stateless if possible.
C. Training W range and distribution that forces the cue without costing speed at 33-35; and whether 40 stays inside.
D. The held-out test list and the pass rule (what counts as "degrades smoothly").
E. What can go wrong with his idea that Claude has missed?
End with the changes to the 237 step list (<= 8 lines).
