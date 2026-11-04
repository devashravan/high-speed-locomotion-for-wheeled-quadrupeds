# Obstacle course: logs\him_rsl_rl\mjlab\highspeed\phase3\2026-11-04_16-35-52_p3_s3\model_7299.pt

cmd vx 1.5 m/s | course 45.6 m | fail at |roll| or |pitch| >= 70 deg, body on the ground, or off the course

## no_payload

**FAILED** left the course sideways at t = 27.82 s, x = 38.83 m

distance 38.83 / 45.55 m, 27.82 s, max roll 10.1 deg, max pitch 69.6 deg, heading drift 46.9 deg, lateral offset 12.0 m

| section | x (m) | in (s) | out (s) | mean speed | max roll | max pitch | result |
|---|---|---|---|---|---|---|---|
| flat | 0.0-6.0 | 0.0 | 4.04 | 1.49 | 1.9 | 7.8 | passed |
| bumps (up to 8 cm) | 6.0-16.0 | 4.04 | 11.18 | 1.4 | 3.6 | 7.8 | passed |
| flat gap | 16.0-19.0 | 11.18 | 13.3 | 1.42 | 2.8 | 10.8 | passed |
| 3 x 10 cm steps up + 30 cm drop back | 19.0-21.65 | 13.3 | 15.62 | 1.14 | 7.1 | 31.1 | passed |
| flat gap | 21.65-23.55 | 15.62 | 16.96 | 1.42 | 0.9 | 7.6 | passed |
| 10 cm hurdle | 23.55-25.25 | 16.96 | 18.38 | 1.21 | 7.1 | 16.5 | passed |
| flat gap | 25.25-28.05 | 18.38 | 20.18 | 1.56 | 0.5 | 4.9 | passed |
| ramp up to 60 cm | 28.05-34.05 | 20.18 | 24.42 | 1.42 | 1.0 | 7.2 | passed |
| deck + 60 cm drop | 34.05-37.55 | 24.42 | 26.76 | 1.5 | 10.1 | 69.6 | passed |
| flat finish | 37.55-45.55 | 26.76 |  | 1.21 | 6.0 | 31.5 | FAILED here |

video: analysis\obstacle_course\2026-11-04_16-35-52_p3_s3_model_7299\no_payload\video.mp4

## payload_10kg

**FAILED** |roll| or |pitch| reached 70 deg at t = 28.16 s, x = 37.0 m

distance 37.0 / 45.55 m, 28.16 s, max roll 7.6 deg, max pitch 73.4 deg, heading drift 27.6 deg, lateral offset 11.47 m

| section | x (m) | in (s) | out (s) | mean speed | max roll | max pitch | result |
|---|---|---|---|---|---|---|---|
| flat | 0.0-6.0 | 0.0 | 4.36 | 1.38 | 2.8 | 5.9 | passed |
| bumps (up to 8 cm) | 6.0-16.0 | 4.36 | 11.82 | 1.34 | 4.9 | 8.5 | passed |
| flat gap | 16.0-19.0 | 11.82 | 14.18 | 1.28 | 2.7 | 7.4 | passed |
| 3 x 10 cm steps up + 30 cm drop back | 19.0-21.65 | 14.18 | 16.7 | 1.06 | 7.6 | 35.2 | passed |
| flat gap | 21.65-23.55 | 16.7 | 18.06 | 1.4 | 1.4 | 9.7 | passed |
| 10 cm hurdle | 23.55-25.25 | 18.06 | 19.44 | 1.23 | 7.2 | 15.0 | passed |
| flat gap | 25.25-28.05 | 19.44 | 21.38 | 1.45 | 1.0 | 4.4 | passed |
| ramp up to 60 cm | 28.05-34.05 | 21.38 | 26.04 | 1.29 | 1.0 | 7.1 | passed |
| deck + 60 cm drop | 34.05-37.55 | 26.04 |  | 1.39 | 6.9 | 73.4 | FAILED here |
| flat finish | 37.55-45.55 |  |  |  |  |  | not reached |

video: analysis\obstacle_course\2026-11-04_16-35-52_p3_s3_model_7299\payload_10kg\video.mp4
