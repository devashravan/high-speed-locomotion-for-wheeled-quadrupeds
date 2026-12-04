# Animal fast-gait mechanics relevant to a faster gait for DHAV-Hy (researcher notes, 4 Dec 2026)

Status: complete for this pass. The per-source reading log (what was opened, with locations) is at the end (S1-S10),
followed by the list of sources that could NOT be opened. Notation: "S#" = source in the log. Everything marked
"Inference" is mine, not the source's. Robot numbers come from 00_robot_context.md and own_measurements_4dec.md.

## Q1. Why do animals switch trot -> gallop? Energy or peak force? Froude numbers

### Takeaway
No single trigger is settled. Horses (470 kg) leave the trot at the energetic crossover; loaded ponies switch at a
fixed peak force; small degus show neither. The consistent facts are kinematic: trot speed rises through stride
frequency, the gallop holds frequency nearly flat and adds speed through stride length, and the switch happens near
Froude 2-3.

### Cited findings
- Horses: max sustained trot speed (Tmax) = energetically optimal transition speed (level 5.09 vs 5.11 m/s; 10 %
  incline 4.44 vs 4.43 m/s); min sustained gallop 0.54-0.62 m/s higher (hysteresis) (S2, Table 1).
- At the switch, stride frequency jumps +7 % (level) / +14 % (incline); gallop swing ~10 % shorter than trot swing at
  the same speed; contact time equal on level (S2, Results / Discussion).
- Transition moved to a lower speed on the incline -> "inconsistent" with a pure force trigger unless incline forces
  are higher; swing duration proposed as another possible trigger (S2, Discussion).
- Farley & Taylor 1991 (as cited in S2, S4): load-carrying ponies switched at a lower speed but at the same "critical
  level of force"; they galloped where the gallop cost MORE than the trot.
- Bone strain drops at the trot -> gallop switch (Rubin & Lanyon 1982; Biewener & Taylor 1986, as cited in S4).
- Degus (180 g): +20 % load did not change transition speed (1.04-1.05 m/s); no cost jump at the switch -> neither
  trigger supported (S4).
- Froude number Fr = v^2/(g * hip height): degus 2.7-2.8 at the switch (S4); mice to rhinoceros 2-3 (Alexander &
  Jayes 1983 as cited in S4).
- Trot: frequency rises ~1.55x from slowest trot to the transition; gallop: frequency rises only ~10 % per doubling
  of speed (S3, Tables 1, 4). Degus: frequency-speed slope 5.2-7.3 strides/m trotting vs 0.5-2.8 galloping (S4).
- Galloping horses 9 -> 15 m/s: stride frequency only 2.0 -> 2.25 Hz (S8). Cheetah 2.4 -> 3.2 Hz from 9 to 17 m/s;
  greyhound ~3.5 Hz, no trend; stride length rises linearly with speed (S1).

### Inferences (mine)
- The robot's legs reach Fr ~1.8-2.1 already. That uses the stance sweep of 2.8 m/s and L 0.386-0.45 m (S4
  inference block). So the legs sit in the animal trot-gallop band at today's sweep. The flying trot's 4.3-4.6 m/s
  sweep is Fr ~4-5.6, well into "gallop territory".
- The animal signature of "the trot is done" is that cadence stops rising (S2 horse plateau). The robot shows this
  too: it is at 4.1 Hz with the knee saturated in swing reversal (00_robot_context). An animal-style gear 3 keeps
  the cadence at ~4 Hz and lengthens the stride. Raising the cadence is the trot's own lever, and that lever is
  already used up.

### Gaps
- Farley & Taylor's force values and Hoyt & Taylor's cost curves were not read (paywalled).
- No source tested a force trigger with forces actually measured across the switch. Every force claim above is
  second-hand.

## Q2. Collision-based view: does sequencing legs (bound / gallop) lower losses vs a trot at high speed, and by how much?

### Takeaway
In collisional models, splitting one large redirection of the CoM velocity into several smaller impulses lowers
positive work: 2 impulses of half size need half the work for a point mass. But the rigid-body model with pitch
inertia (S5) predicts trot -> canter -> TROT AGAIN at the highest speeds. And a heavy-legged robot optimisation (S6)
finds that the cheap high-speed gaits are those with SHORT, split flights. No source gives a %-saving of gallop vs
trot at a matched high speed.

### Cited findings
- Halving impulse size and doubling impulse number halves the work (point mass; S5 Sec. 3, Eqs 3-4). Ruina et al.
  2005 principle (quoted in S5 Sec. 10): make every collision "pseudoelastic".
- A trot puts simultaneous hind + fore vertical impulses through the CoM, so there is no pitching. A canter uses 3
  impulses per stride and a gallop 4 (S5 Secs 2, 6).
- Map of the cheapest gait (S5 Fig. 3a, Sec. 8): tolt (slow, long periods) -> trot -> canter (higher speed / steeper
  impulse angles) -> trot again at the highest speeds. The predicted trot-canter speed is ~2x the observed one. Real
  canter impulse angle is ~6 deg; zero pitch would need 27-30 deg, so animals accept pitch (S5 Sec. 13.1).
- Pitch inertia I^ = 4I/(m L_back^2); I^ = 1 puts hip and shoulder at each other's centre of percussion (S5 Eq. 9,
  Sec. 4).
- Galloping dogs (hypothesis in the paper, not tested): separate contacts may reduce collisional losses and vertical
  CoM motion vs a bound; "a gallop may generate higher speeds because it is more efficient" (S7 Discussion).
- Racehorse gallop energy is dominated by forward KE swings; elastic storage is small; the authors call this
  consistent with a collision-based model with propulsion by hind-limb retraction (S8).
- A1 model (legs ~60 % of mass): cheapest bound above 1.3 m/s = B2 (two flights, no all-down phase, duty ~0.5,
  ~5 Hz); extended-flight bound most costly (S6 Fig. 4). Gallops on A1: two-flight G2 cheapest above 3 m/s and the
  only class reaching 6.6 m/s (S10 Fig. 4, Sec. III-A).
- Xi et al. 2016 (abstract only): at high speed gallop ~= trot in cost; transitions driven mainly by damping and
  negative actuator work, collisions a small role (S6 note).

### Inferences (mine)
- Our goal is top speed, not cost of transport. The collisional argument matters mainly through peak force: more,
  smaller contacts mean lower peak load per leg (dog gallop 1.5-2.2 BW per limb at 9.2 m/s, S7, vs our trot front
  legs 2.3 BW). That is a secondary benefit for the knee, not a speed gain in itself.
- For the robot, I^ = 4 x 1.27 / (22.9 x 0.447^2) = 1.11, close to 1. So a lone front or hind impulse mostly pitches
  the body about the other girdle and barely heaves it. This matches the 6.5 rad/s pitch rate after a lone front
  stance in the old planar bound search.

### Gaps
- No quantitative trot-vs-gallop loss comparison at matched high speed (Ruina 2005 and Bertram & Gutmann 2009 not
  opened).
- None of the models found includes a driven wheel at the foot.

## Q3. What limits top speed: swing time, stance force, or stance sweep?

### Takeaway
In galloping animals, neither swing time nor peak forelimb force was shown to be binding: the minimum swing time was
"not often utilised" and forelimb peak force stays flat at ~3 BW while stance shortens. Speed comes from stride
length at near-constant frequency, with the hind limbs taking more of the support and propulsion as speed rises.
In humans (abstract only) greater support force in shorter contact, not faster swing, separates fast from slow
runners. For the robot the binding item is different: the knee is saturated in SWING reversal and the stance sweep
is capped by the same-side wheel gap.

### Cited findings
- Swing time (non-lead forelimb): cheetah 0.27 s mean, greyhound 0.24 s; minima 0.20 / 0.19 s; humans ~0.37 s,
  horses ~0.35 s (cited in S1 Introduction). "The minimum possible swing time was not often utilised" (S1
  Conclusion).
- Forelimb peak vertical force constant with speed, 500-900 N, ~3.0 BW; vertical impulse falls as stance shortens;
  "it seems unlikely that a peak force limit has been reached" (S1). Hindlimb peak rises ~200 -> 900 N (cheetah)
  (S1).
- Load shifts to the hind limbs with speed: extrapolated 70 % (cheetah) / 62 % (greyhound) on the hind limbs at
  18 m/s (S1).
- Max stride frequency 3.9 Hz in both species (S1).
- Dog gallop at 9.2 m/s: stance 71-75 ms per limb; peak 2.1-2.2 BW fore, 1.5-1.6 BW hind; net propulsion from the
  hind limbs, forelimbs net ~0 fore-aft (struts that brake then push) (S7 Table 2, Results).
- Horse gallop: hind-limb retraction does the work; energy lost in fore stance is returned in hind stance (S8).
- Humans (abstract only): decline vs incline top speed 9.96 vs 7.10 m/s with 2.30 vs 1.76 BW mean support force;
  minimum swing time similar (+8 %) (Weyand 2000, abstract via search).
- Horse trot -> gallop: the gallop's swing is ~10 % shorter at the same speed (S2).

### Inferences (mine)
- Our trot front leg: 150 ms swing, 91 ms stance, 4.08 Hz (own_measurements 1). Its swing is already shorter than
  any animal minimum (0.19 s), and its knee hits the motor limit in the swing reversal. So, unlike in animals,
  SWING TIME / swing reversal IS binding for us. A faster gear should not need a shorter swing.
- Speed = stride length x frequency. At fixed 4.08 Hz, 7.0 m/s mean needs a 1.72 m stride vs 1.53 m now (+12 %).
  The animal way is a longer stride from longer stance travel and/or flight. Our stance travel is 0.26 m (2.83 m/s
  x 0.091 s) and is capped by the same-side wheel gap in a trot.
- Same-side scissoring by gait (my kinematic reasoning; not from a source):
  - Trot: same-side fore and hind are ~half a cycle apart. A bound has the same relation (pairs in antiphase), so a
    pure bound does NOT relieve the same-side wheel-gap cap.
  - Pace: same-side legs move together, so no scissoring.
  - Pronk: all legs together.
  - Gallop: fore-hind lag below 0.5, so the gap is less tight.
  Check this against the actual phase offsets before committing to a bound.
- Animal division of labour = front legs as struts and redirectors, hind legs as propulsors. The robot's hind thighs
  are nearly idle (6 % at limit, range 0.36 rad), so a gait that makes the hind pair the propulsors (bound /
  half-bound / gallop) has motor room to spend. In the animals this comes with back extension during hind stance
  (S7). The robot has no spine, so hind sweep must come from the thigh alone.

### Gaps
- Weyand 2000/2010 were not read in full. Usherwood & Wilson 2005 not read.
- No animal source separates "stance sweep speed" as a limit; animals have no wheel-rim term. The decomposition
  rim + sweep is ours.

## Q4. Optimal-gait models: which gait wins at high speed, and how does leg mass change it?

### Takeaway
On the one heavy-legged model I could read in full (A1, legs ~60 % of mass), the fastest and cheapest high-speed
gaits are those with TWO short flight phases and duty ~0.5:
- bound B2: best above 1.3 m/s (S6);
- gallop G2: best above 3 m/s, and the only class that reached 6.6 m/s (S10).

The rigid-body collisional model predicts trot again at the very highest speeds (S5). Xi 2016 (abstract only) has
gallop ~= trot at high speed. I found no paper that isolates the effect of leg mass on which gait is optimal.

### Cited findings
- B2 bound (two flights): duty ~0.5 and stride ~0.2 s nearly constant over speed. Swing work rises sharply with
  speed in every bound, and BE's total work nearly doubles from 2 to 3.5 m/s (S6 Fig. 5).
- Feasible top speeds on A1: pronk 4.7, BG 4.4, BE 3.6, B2 4.6 m/s (S6); gallops G0 5.5, GG / GE 5.8, G2 6.6 m/s
  (S10).
- Rotary vs transverse sequence: no meaningful difference in cost or pitch (S10).
- The authors credit flight phases that "allow longer strides and ballistic motion" for G2's high-speed advantage
  (S10 Sec. IV).

### Inferences (mine)
- The A1 results match the animal pattern of "fixed cadence, longer stride" and favour short, split flights over one
  long flight. That fits the team lead's rule against a high-flight gait. Caveats: A1 has point feet, CoT (not top
  speed) is the objective, and A1 is half our mass.
- The heaviness of our legs argues for gaits that do not demand faster swing (swing work grows fastest with speed,
  S6). A sequenced gait that adds stride length through flight and a hind-driven push, at unchanged ~4 Hz, is
  consistent with this.

### Gaps
- Xi 2016, Gan 2018 and any Yesilevskiy leg-mass study: not read in full (paywall / offline lab site). A direct
  "leg-mass fraction vs optimal high-speed gait" result was not found.

## Q5. Trunk pitch, flight phases, duty factors in bounds / gallops

### Takeaway
Fast gallops pitch the trunk 10-20 deg peak to peak:
- horse: 11 deg at 7 m/s rising to 19 deg at 17 m/s (S8);
- A1 gallop optimum at 5 m/s: 10 deg (no flight) to 20 deg (two flights) (S10).

In animals the gathered flight stays constant with speed while the extended flight grows (S1). Dog gallop stances
are 71-75 ms at 9.2 m/s (S7).

### Cited findings
- Horse gallop pitch range 11.2 deg (7 m/s) -> 19.0 deg (17 m/s); pitch angular KE up to ~1000 J in stance, ~0 in
  flight (S8).
- A1 gallop pitch range at 5 m/s (S10 Fig. 5):
  - G2: 20 deg (rotary), 16 deg (transverse);
  - GG: 14 deg;
  - GE: 12 / 11 deg;
  - G0: 10 deg.
  With a QP controller in Gazebo, G2 pitched ~7 deg (S10 Sec. III-C).
- Cheetah / greyhound: gathered aerial phase does not change with speed; extended aerial phase lengthens with speed
  (S1). Horse: total contact time and aerial time "almost independent of speed" (S8).
- Bound with phase delays -> more torso rotation than a trot; total angular momentum is conserved in flight and
  exchanged between front and rear stances (S6 Sec. III-C).
- Horse trot suspension plateaus ~90 ms at the highest speeds (Weishaupt 2010, search snippet only).

### Inferences (mine)
- An acceptable "bound with natural pitching" on this robot should expect ~10-15 deg of pitch range. The animal and
  A1 numbers say the low-pitch end (~10 deg) comes with less flight, and the high-speed end with more pitch.

### Gaps
- Numeric duty factors and airborne fractions at top speed for cheetah / greyhound sit only in figures I could not
  read (S1). Hildebrand's tables were not read.

## Q6. Within-stride surge of trunk / CoM forward speed: trot vs gallop

### Takeaway
Racehorse gallop: forward CoM speed swings ~+-5 % within a stride (14.17 -> 15.78 m/s at ~15 m/s). The speed dips
in lead-fore stance and peaks at the end of hind stance (S8). I found no measured within-stride surge for a
steady animal trot. For a trot, the only numbers are our own: trunk peak / mean 1.02-1.03 (trot) and 1.15 (flying
trot).

### Cited findings
- Gallop: craniocaudal KE "+-6000 J (14.17 to 15.78 m/s)"; external energy fluctuation 4 / 6 / 10 kJ at 9 / 12 /
  15 m/s, dominated by forward KE (S8 Discussion).
- Gallop: decelerate in lead-fore stance, accelerate through hind stance, max near the end of hind stance (S8).

### Inferences (mine)
- In animals trunk ~ CoM. On the robot (trunk 35 % of mass), any gait whose stance legs sweep back together while
  swing legs are not moving forward at the same moment makes the trunk surge ahead of the CoM. By momentum,
  v_trunk - v_CoM = (m_legs/M) x (mean backward speed of all legs relative to the trunk).
- A sequenced gait (hind pair pushing, front pair in late swing) therefore raises the scoreboard's trunk-peak Vmax
  above the mean more than a trot does. The CoM surge itself (~+-5 % in horses) adds on top. Both effects peak at
  the end of the hind push.
- This is consistent with the rig estimate "+10 % for pairs a quarter stride apart" (00_robot_context). It is NOT
  validated on the free robot.

### Gaps
- No trot surge data in the animal literature I could open (Cavagna et al. 1977 and Lee et al. 1999 not read).

## Sources read log (raw notes per source)

### S1. Hudson, Corr & Wilson 2012, J Exp Biol 215:2425-2434, doi 10.1242/jeb.066720 (cheetah vs greyhound gallop)
READ: journal HTML (https://journals.biologists.com/jeb/article/215/14/2425/10852/) - Summary, Introduction, Methods,
Results, most of Discussion, Conclusion, Fig. 8 caption. NOT readable: Tables 1-2 (images; regression coefficients);
per-limb duty factors and stance times at top speed are only in figures (not extracted).
Source says:
- Speeds measured: cheetah 8.7-17.8 m/s, greyhound 9.9-19.0 m/s (Results, Stride parameters). Force trials up to
  15.0 / 16.3 m/s (Results, Limb forces).
- Gait: both used a ROTARY gallop; sequence NLFL -> LFL -> GATHERED aerial phase -> NLHL -> LHL -> EXTENDED aerial
  phase (Fig. 2 caption). Cheetahs often switched lead and completed a transverse-type sequence (Discussion).
- Stride frequency: cheetah mean rises 2.4 -> 3.2 Hz with speed; greyhound no consistent trend (~3.5 Hz) (Discussion,
  Fig. 3). Max stride frequency observed 3.9 Hz in both (Discussion). Stride LENGTH rose linearly with speed in both
  species (Results, Fig. 3).
- Swing time (non-lead forelimb): cheetah mean 0.27 +- 0.01 s, greyhound 0.24 +- 0.02 s; fastest 0.20 s / 0.19 s
  (Discussion). Introduction cites humans ~0.37 s, horses ~0.35 s. Conclusion: "the minimum possible swing time was
  not often utilised" -> swing time was NOT shown to be the binding limit at the speeds recorded.
- Stance time decreased with speed for all limbs (Results). Duty factor: cheetah lower than greyhound on all limbs
  except the lead hindlimb (Results).
- Forces: forelimb peak vertical force roughly constant with speed, 500-900 N, ~3.0 body weights max (Discussion);
  cheetah hindlimb peak rises ~200 -> 900 N with speed (Discussion). Conclusion: forelimbs keep a constant peak force,
  "reducing vertical impulse as stance time decreases"; "it seems unlikely that a peak force limit has been reached".
- Load share: cheetah ~25 % per limb; greyhound forelimbs 56 +- 5.5 %, non-lead hind 26 %, lead hind 18 % (Results).
  Extrapolated to 18 m/s: hindlimbs carry 70 % (cheetah), 62 % (greyhound) (Summary, Discussion). Hindlimbs take a
  greater share of support as speed rises (Conclusion).
- Flight: gathered aerial phase longer in cheetah and did NOT change with speed; extended aerial phase INCREASED with
  speed in both (Results, chi-square tests). No absolute durations in the readable text.
- Power limit: the authors could not infer anything about it (Discussion). Fig. 8 caption: greyhound applied large
  propulsive forces on artificial grass but not on concrete; Fx/Fz used as a friction estimate.
Inference for DHAV-Hy (mine):
- In galloping animals the forelimb peak force stays capped (~3 BW) while speed rises by shortening stance, and the
  extra support shifts to the hind limbs. Our trot's front legs already peak at 2.3 BW (own_measurements 1); a
  sequenced gait that loads the hind legs more matches our hind thighs having motor room (6 % of time at limit).
- Animals add speed mainly by stride length at near-constant frequency. Our trot's stance length is capped by the
  same-side wheel gap; the animal route to more speed is a longer effective stride, which needs a footfall pattern in
  which same-side legs do not scissor toward each other.

### S2. Wickler, Hoyt, Cogger & Myers 2003, J Exp Biol 206:1557-1564, doi 10.1242/jeb.00276 (energy vs force trigger)
READ: full text HTML incl. Table 1 and figure captions (figure images not read).
Source says:
- 7 horses, 467 +- 68 kg, treadmill, level and 10 % incline (Methods). Transition measured as Tmax (max sustained trot)
  and Gmin (min sustained gallop).
- Table 1 means (m/s): level EOTS 5.11, Tmax 5.09, Gmin 5.71; incline EOTS 4.43, Tmax 4.44, Gmin 4.98. EOTS =
  speed where trot and gallop O2 cost are equal. Tmax did not differ from EOTS (level diff 0.07, P = 0.597; incline
  -0.03, P = 0.912) (Results).
- There is a hysteresis band: Gmin is ~0.54-0.62 m/s above Tmax (Results).
- Stride frequency: trot frequency rose linearly with speed up to the transition, then levelled; at the switch to
  gallop it JUMPS +7 % (level, P = 0.0008), +14 % (incline) (Results, Figs 2-3). Heglund & Taylor allometry
  predicted 100 strides/min at 5.8 m/s; observed Gmin 109 strides/min at 5.7 m/s (Discussion).
- Swing phase ~10 % shorter in the gallop than the trot at the same speed (Discussion). Contact time did not differ
  between trot and gallop at overlapping speeds on the level (Results).
- On the incline the transition moved to a LOWER speed, which the authors say is inconsistent with a pure
  peak-force trigger unless forces are higher on the incline; they suggest swing-phase duration as another possible
  trigger (Discussion).
- As cited in this paper (secondary, I could not open the originals): Farley & Taylor 1991 (Science 253:306) - ponies
  (~140 kg) carrying load switched at a lower speed but at the same "critical level of force", and galloped at speeds
  where the gallop cost MORE than the trot -> force trigger; Hoyt & Taylor 1981 (Nature 292:239) - ponies' preferred
  speeds within each gait sat at the minimum of cost per distance and transitions matched metabolic economy.
Inference for DHAV-Hy (mine):
- The animal evidence is split: horses at ~470 kg change gait near the energetic crossover; loaded ponies change at a
  fixed peak force. The common observation is that the TROT reaches a ceiling where its stride frequency stops rising
  and the gallop then raises frequency (+7-14 %) and shortens swing (~10 %). For our robot the trot's binding limit
  is the knee in swing reversal (own_measurements 1); an animal-style switch is "when the trot can no longer raise
  cadence / sweep, change to a gait that takes the next increase differently".

### S3. Heglund & Taylor 1988, J Exp Biol 138:301-318, doi 10.1242/jeb.138.1.301 (speed-frequency relations)
READ: journal HTML full text, but equations and Tables 1-4 are images -> coefficients NOT read. Also read a secondary
summary (originalwisdom.com) - used only where marked.
Source says (body text):
- 16 species, ~30 g mouse to 680 kg horse, steady treadmill running (Methods; secondary summary list).
- TROT: stride frequency rises ~linearly with speed, ~1.55-fold from minimum trot speed to the trot-gallop
  transition; zero-speed intercept averages 1.23 +- 0.11 Hz (Results, Table 1 regression).
- GALLOP: stride frequency rises only ~10 % per doubling of speed (Results, Table 4) -> speed in the gallop comes
  almost entirely from stride length (also stated in the secondary summary's conclusions).
- Trot-gallop transition speed scales with body mass^0.22 (text, "equation 3", Table 2); preferred trot and gallop
  frequencies ~ mass^-0.14 (Table 3). Secondary summary example: mouse starts galloping ~0.8 m/s, 170 kg pony ~5 m/s.
Inference for DHAV-Hy (mine):
- Our trot at 4.1 Hz is already at a frequency where the swing reversal binds (knee). The animal pattern is: trot
  speed is bought by frequency, gallop speed by stride length at near-fixed frequency. A faster gear for us should
  therefore be judged by "does it lengthen stride at the same ~4 Hz", not by raising cadence.

### S4. Iriarte-Diaz, Bozinovic & Vasquez 2006, J Exp Biol 209:4061-4066 (trot-gallop trigger in small mammals; Froude)
URL: https://journals.biologists.com/jeb/article/209/20/4061/16386/What-explains-the-trot-gallop-transition-in-small
READ: full text HTML (Methods, Results, Discussion; Table 1 as text). Supplementary Figs S1-S2 not read.
Alexander & Jayes 1983 (J Zool 201:135) itself: NOT opened (Wiley paywall); only cited values below.
Source says:
- 11 degus, 180.5 +- 6.4 g; control vs +20 % mass (overfed or saline-injected) (Methods).
- Trot-gallop transition 1.05 / 1.04 / 1.04 m/s, no effect of +20 % load (F = 1.40, P > 0.1) (Results).
- Froude number at transition Fr = v^2/(g L), L = hip height at midstance: 2.8 / 2.7 / 2.8 (Discussion).
  As cited there: Alexander & Jayes 1983 - mammals from mice to rhinoceros switch trot -> gallop at Fr 2-3; human
  walk-run at Fr ~0.5 (Kram et al. 1997).
- Cost of transport did not differ just before vs after the transition (no energetic jump) (Results, Fig. 1).
- Stride frequency vs speed slope: trot 5.2-7.3 strides/m, gallop 0.5-2.8 strides/m (Results) -> again: gallop
  speed comes from stride length.
- Cited background (Introduction): bone strain DROPS at the trot -> gallop shift (Rubin & Lanyon 1982; Biewener &
  Taylor 1986). Authors' conclusion: no evidence for either a force trigger or an energy trigger in this small
  mammal; suggest small animals can re-posture to keep bone stress constant; Froude agreement may be coincidental
  (Discussion).
Inference for DHAV-Hy (mine, arithmetic from 00_robot_context numbers):
- Leg length L for Froude: trunk height 0.386 m (own_measurements 1) to ~0.45 m (hip-to-axle 0.364 + wheel radius
  0.086). Fr = v^2/(g L): at the current 6.24 m/s mean, Fr = 8.8-10.3; animals switch to a gallop at Fr 2-3, i.e.
  v = 2.8-3.7 m/s for this leg length. But for a wheeled leg the relevant speed for leg dynamics is the stance SWEEP
  (2.8 m/s front now), which is Fr ~1.8-2.1 - i.e. our legs are working right at the animal trot-gallop band, and
  the 4.3-4.6 m/s sweep of the flying trot is Fr ~4.2-5.6 (gallop territory). This framing is my own; no source
  treats wheeled legs.

### S5. Usherwood 2020, J Exp Zool A 333:9-19, PMC6916616 (collisional model extended to a pitching rigid body)
READ: full text on PMC (all sections, equations, figure captions). Figure plots themselves not visible.
Ruina, Bertram & Srinivasan 2005 (J Theor Biol 237:170): COULD NOT OPEN (Cornell PDF server refused HTTPS); only what
Usherwood quotes from it is used.
Source says:
- Model: rigid trunk, impulses at hip and shoulder girdles, CoM midway (Sec. 2). Dimensionless pitch inertia
  I^ = 4 I / (m L_back^2) (Eq. 9); I^ = 1 puts hip and shoulder at each other's centre of percussion (an impulse at one
  girdle does not move the other girdle vertically) (Sec. 4). Speed V^ = V/sqrt(g L_leg) (Eq. 13), stride period
  T^ = T/sqrt(L_leg/g) (Eq. 14). Leg mass / swing cost NOT modelled; elasticity excluded (Sec. 2).
- Cost = positive work done by impulses that redirect the CoM velocity (Sec. 7). With point-mass reasoning, twice as
  many impulses of half the size need half the work (Sec. 3, Eqs 3-4). Ruina et al. 2005 principle quoted:
  "even with no elastic recovery, it is energetically beneficial to make every collision a pseudoelastic collision"
  (Sec. 10).
- Trot = paired, simultaneous hind+fore vertical impulses through the CoM -> NO pitching (Sec. 2). Canter = 3 impulses
  per stride (hind, paired, fore); gallops = 4 (Sec. 6).
- Result map (Fig. 3a, Sec. 8): tolt at low speed / long periods; trot at intermediate; CANTER at higher speeds or
  steeper impulse angles; and TROT AGAIN at the highest speeds. Predicted trot-canter transition is "about double
  that observed". Canter condition Eq. 17: theta = (2/3) atan(T^ / (2 V^)). Real canter impulse angle ~6 deg vs 27-30
  deg needed for zero pitch -> real animals accept pitching as a compromise (Sec. 13.1).
Inference for DHAV-Hy (mine, arithmetic):
- I^ for our robot = 4 x 1.27 / (22.9 x 0.447^2) = 1.11 (whole-robot pitch inertia from 00_robot_context; with legs
  counted as rigid with the trunk). So a single front or hind impulse barely disturbs the other girdle vertically,
  but it does pitch the body: consistent with the 6.5 rad/s pitch rate seen after a lone front stance in our planar
  bound search.
- The collisional view says sequencing helps when each stance must redirect the CoM by a large angle (long flight,
  big vertical speed change). In our low-flight trot (11 % airborne) the redirection per stance is small, and the
  model even predicts a return to the trot at the highest speeds (Fig. 3a) -> energy-loss arguments alone do NOT
  force a gallop on us; the useful reasons are kinematic (stance travel, swing time), not collisional.

### S6. Alqaham, Cheng & Gan 2023, arXiv 2303.04861 "Energetic analysis on the optimal bounding gaits of quadrupedal robots"
READ: full arXiv HTML (Secs II-IV, figure captions; plotted values only where stated in text).
Why relevant: Unitree A1 model whose legs are ~60 % of the mass (Sec. III-C) - the closest heavy-leg case found.
Source says:
- 18-DOF floating base, distributed link masses, A1 12.45 kg; trajectory optimisation (FROST, Bezier virtual
  constraints), cost of transport minimised (Sec. II).
- Four bound families (Sec. II-B, Fig. 2): pronk-forward PF; bound with EXTENDED suspension BE; bound with GATHERED
  suspension BG; bound with TWO flight phases B2 (no all-legs-down phase).
- Feasible speeds: PF 0.1-4.7, BG 0.4-4.4, BE 0.5-3.6, B2 0.3-4.6 m/s (Sec. III-A).
- COT (Fig. 4, Sec. III-A): B2 most efficient above 1.3 m/s up to 4.5 m/s; BE the most costly over nearly the whole
  range; PF best COT 0.33 at 1.1 m/s. B2 keeps duty factor ~0.5 and stride ~0.2 s (~5 Hz) almost constant over speed.
- Joint work (Fig. 5, Sec. III-B): swing-phase work rises sharply with speed; BE total work nearly doubles from
  2.0 to 3.5 m/s; B2's front-calf positive work at 3.5 m/s is ~1/3 of BE's and BG's.
- Angular momentum (Fig. 6, Sec. III-C): total angular momentum is conserved in flight; front and rear stance
  exchange it; bound phase delays cause "more pronounced torso rotation than trotting". Front legs mainly propel; hind
  legs strike rigidly (attributed to A1's rear-calf geometry).
- No trunk pitch amplitudes or flight fractions reported; no trot or gallop optimised for comparison.
Also: Xi, Yesilevskiy & Remy 2016 (IJRR 35:1140) - ABSTRACT ONLY (SAGE paywall; ResearchGate no full text). Abstract
claims: planar quadruped, optimal gaits four-beat walk (slow), trot (intermediate), and at high speed "galloping and
trotting ... with nearly equal performance"; transitions driven mainly by damping losses and negative actuator work,
collisions a small role. Not used for conclusions (abstract only).
Inference for DHAV-Hy (mine):
- On a heavy-legged robot, the energetically best bound at speed is the one with two short flights and a ~0.5 duty
  factor (B2: front pair and hind pair each land in their own flight gap), not a long extended or gathered flight.
  That matches the team lead's wish (bound with pitching, low flight). Caveat: A1 has point feet and no wheels; COT is
  not our objective (top speed is).
- Swing work grows fastest with speed in every bound; a gait that keeps stride frequency fixed (~5 Hz on A1) and
  lengthens stride avoids pushing the swing further - again the animal "gallop = stride length" pattern.

### S7. Walter & Carrier 2007, J Exp Biol 210:208-216, doi 10.1242/jeb.02645 (ground forces of galloping dogs)
READ: full text HTML incl. Tables 1-2 (Methods, Results, Discussion).
Source says:
- 6 dogs, 23.3-34.2 kg, rotary gallop, mean 9.2 +- 0.3 m/s (individual means 8.4-10.2) (Table 1, Results).
- Peak vertical force (Table 2, body weights): lead fore 2.12, trailing fore 2.23, lead hind 1.64, trailing hind 1.47.
- Contact times (Table 2): lead fore 74.5 ms, trailing fore 70.8, lead hind 71.5, trailing hind 74.3 ms.
- Vertical impulse (Table 2, BW ms): 91.7 / 91.8 / 70.0 / 68.6 (fore / fore / hind / hind); forelimbs carry 57 % of
  vertical impulse (Discussion). Fore-aft impulses (BW ms): accelerating 10.8 / 12.3 / 13.0 / 10.7, decelerating
  -11.0 / -9.80 / -5.41 / -5.43. Forelimb braking impulse 92 % larger than hindlimb; NET fore-aft impulse is
  propulsive in the hindlimbs and ~zero in the forelimbs (Results).
- Limb roles (Discussion): forelimbs act like elastic struts (trailing fore accelerates, lead fore brakes); hindlimbs
  are actively retracted / extended (propulsion). Back extension mainly during hindlimb stance.
- Why the gallop is fastest (Discussion, hypothesis, not tested): more, separated contacts reduce collisional losses
  (citing Ruina et al. 2005) and a gallop needs less vertical COM motion than a bound for the same stride length;
  "a gallop may generate higher speeds because it is more efficient"; a bound may give more power per limb.
- No pitch angles or pitching moments reported (yaw / roll moments "cannot be determined").
Inference for DHAV-Hy (mine):
- Dog gallop peak forces are only 1.5-2.2 BW per limb with ~70-75 ms stance at 9.2 m/s - LOWER than our trot's
  2.3 BW front peak with 91 ms stance, because four separate contacts share the support. A sequenced gait spreads
  support over more, smaller contacts; for us this means lower peak load per leg (relevant to knee torque).
- Division of labour: front = strut / brake-redirect, hind = propulsor. Our robot today has the opposite usage
  pattern in the thighs (front thighs 25 % at limit, hind thighs 6 %); a gait giving the hind legs the propulsive
  role would use the idle hind-thigh capacity.

### S8. Pfau, Witte & Wilson 2006, J Exp Biol 209:3742-3757, doi 10.1242/jeb.02439 (racehorse gallop CoM, pitch, surge)
READ: full text HTML in two parts (Methods, Results, Discussion, figure captions). Figure plots not visible.
Source says:
- 7 Thoroughbreds, 480 kg, field gallop 7-17 m/s, trunk-mounted inertial sensor; 1107 strides analysed (Methods,
  Results). CoM placed 250 mm below / 200 mm behind the withers sensor (Methods).
- Stride frequency 2.0 / 2.1 / 2.25 Hz at 9 / 12 / 15 m/s; total contact time and aerial duration "almost
  independent of speed"; overlap of contact phases shrinks with speed (Discussion).
- FORWARD SPEED SURGE: craniocaudal kinetic energy swings "about +-6000 J (14.17 m s-1 to 15.78 m s-1)" at ~15 m/s
  (Discussion) -> 1.6 m/s peak-to-peak, about +-5 % of mean (my arithmetic). External energy fluctuation per stride
  4 / 6 / 10 kJ at 9 / 12 / 15 m/s and is "dominated by changes in forward kinetic energy" (Discussion).
- Phase of the surge (Discussion): CoM DEcelerates during lead-fore stance; energy rises before and through hind
  stance (work by hind-limb retraction), maximum near the end of hind stance; fore-stance losses are returned in the
  hind stances. Craniocaudal velocity has one (bimodal) minimum and one maximum per stride (Results, Figs 4-5).
- PITCH: trunk pitch range 11.2 deg at 7 m/s rising to 19.0 deg at 17 m/s (Results, Figs 6-9); pitch angular kinetic
  energy up to ~1000 J at 15 m/s, in stance, ~0 in flight (Discussion). Vertical CoM excursion falls with speed:
  185 mm at 7 m/s -> 83 mm at 17 m/s; fore-aft CoM excursion 75 -> 89 mm (Results, Fig. 8). Aerial-phase vertical
  acceleration ~ -1 g at all speeds.
- Elastic storage small vs the energy fluctuation: high-speed gallop "does not fit classical spring mass mechanics";
  consistent with a collision-based model and hind-leg-retraction propulsion (Abstract, Discussion).
Inference for DHAV-Hy (mine):
- A horse gallop's whole-body forward speed swings ~+-5 % within a stride and its trunk pitches 11-19 deg peak to
  peak. In the animal the trunk carries most of the mass, so trunk speed ~ CoM speed. On our robot (trunk 35 % of
  mass) the same CoM surge would show up larger in the trunk; a gallop/bound-like footfall would raise the
  scoreboard's trunk-peak Vmax more than the mean (consistent with the rig estimate "pairs a quarter stride apart
  ~ +10 %", own_measurements / 00_robot_context).
- The surge peaks at the end of hind stance and dips in fore stance -> trunk peak speed would occur right after the
  hind pair pushes, i.e. in the extended flight / just before front touchdown.

### S9. Williams, Tan, Usherwood & Wilson 2009, Biol Lett 5:610-613, PMC2781967 ("Pitch then power")
READ: full text on PMC; equations are images (Eq. 1.1 formula NOT readable; only its variables).
Source says:
- Acceleration at low speed is limited by avoiding net nose-up pitch (Eq. 1.1, uses g, hip-to-CoM distance L_caud and
  hind-leg length L_leg); deceleration by avoiding tail-up pitch; above ~5 m/s maximum acceleration is consistent
  with constant, limited power (Sec. 3b). Greyhounds ~10 m/s^2, horses ~6 m/s^2 at low speed (Sec. 3b).
  Greyhound L_leg 0.59 m, L_caud 0.57 m (Sec. 2a). Power: 60 W/kg (greyhound accel), 30 W/kg (pony) (Fig. 2 caption).
Usherwood & Wilson 2005 (Nature 438:753, "No force limit on greyhound sprint speed"): NOT opened (paywall). Abstract
(from search snippet): on a tight bend greyhounds keep foot-contact timing and accept ~65 % higher limb forces.
Inference for DHAV-Hy (mine): I could not read Eq. 1.1, so I do not compute the robot's pitch-limited acceleration
from it. Qualitatively: the launch nose-dip / nose-up problem in our dash start is the same "pitch-avoidance"
limit animals face; it is separate from the top-speed question.

### S10. Alqaham, Cheng & Gan 2025, arXiv 2503.13716v2 "16 Ways to Gallop" (optimal gallops on an A1 model)
READ: full arXiv HTML (Secs II-IV, figure captions). Robot mass breakdown not given in this paper (A1; the same group's
2023 paper, S6, gives legs ~60 % of mass).
Source says:
- 16 gallop footfall sequences = {transverse, rotary} x {G0 no flight, GG gathered flight, GE extended flight, G2 two
  flights} x {two leading fores}; classes defined by duty factor, fore lag, hind lag, fore-hind lag (Sec. II-A,
  Figs 1, 3). Direct collocation (FROST / Ipopt), objective = work-based CoT (Eq. 5).
- Feasible speeds: G0 0.5-5.5, GG / GE 0.6-5.8, G2 0.5-6.6 m/s (Sec. III-A). (A1 is ~0.3 m leg; so G2 reaches the
  highest speed in this model.)
- CoT (Fig. 4): G0 cheapest below 1.5 m/s (0.18 at 0.5 m/s); all ~0.2 at 2-3 m/s; G2 cheapest above 3 m/s (~0.5
  near 5.5 m/s, others higher). Rotary vs transverse nearly identical.
- TRUNK PITCH range at 5 m/s (Sec. III-B2, Fig. 5): G2 ~20 deg rotary (-15 to +5), 16 deg transverse; GG 14 deg;
  GE 12 / 11 deg; G0 10 deg. Pitch is set by flight-phase class, not by rotary vs transverse sequence. Roll: G2 the
  smallest (4-5.5 deg). Gazebo test of G2 with a QP controller: pitch range ~7 deg (vs 12 deg optimised; Sec. III-C).
- Authors' conclusion (Sec. IV): flight phases allow longer strides and ballistic motion -> G2 best at high speed;
  continuous contact (G0) best at low speed.
- Not reported: flight fractions, duty factors, stride frequency, forward velocity fluctuation.
Inference for DHAV-Hy (mine):
- On a heavy-legged small quadruped model, the speed-optimal sequenced gaits pitch 10-20 deg peak to peak; the
  lowest-pitch gallop (G0, no flight, ~10 deg) is not the high-speed one. A "bound/gallop with modest pitch" therefore
  implies roughly 10-15 deg of pitch range; the team lead's acceptance of bound pitching must be checked against these
  magnitudes. Our current trot pitches +-0.8 deg; the flying trot -4 to +15 deg.

### Sources I tried but could NOT open (nothing from them is used except where marked "as cited in")
- Hoyt & Taylor 1981, Nature 292:239 - paywall. Only as cited in Wickler 2003 (S2).
- Farley & Taylor 1991, Science 253:306 - paywall. Only as cited in Wickler 2003 (S2) and Iriarte-Diaz 2006 (S4).
- Alexander & Jayes 1983, J Zool 201:135 - paywall. Only the Fr 2-3 value as cited in Iriarte-Diaz 2006 (S4).
- Ruina, Bertram & Srinivasan 2005, J Theor Biol 237:170 - author PDF server refused the connection. Only as quoted
  in Usherwood 2020 (S5).
- Bertram & Gutmann 2009, J R Soc Interface 6:549 - publisher 403; the originalwisdom.com link is a third-party
  summary, not the paper. NOT used. (Search snippets say: transverse = hind-initiated redirection, rotary = fore-
  initiated; main flight in the cheetah-like gallop occurs when forward speed is highest. Snippet only.)
- Weyand et al. 2000, J Appl Physiol 89:1991 - publisher 403 (full text and PDF). ABSTRACT ONLY via search snippet:
  faster humans apply greater support forces in briefer contacts; decline vs incline top speeds 9.96 vs 7.10 m/s with
  mean support force 2.30 vs 1.76 BW and minimum swing time similar (+8 %). Not used for conclusions beyond this.
- Usherwood & Wilson 2005, Nature 438:753 - paywall; abstract snippet only (S9).
- Xi, Yesilevskiy & Remy 2016, IJRR 35:1140 - abstract only (S6). Remy-lab preprint site is offline.
- Gan, Yesilevskiy, Zaytsev & Remy 2018 (J R Soc Interface 15:20180455) - NOT read. A search snippet says the model
  uses infinitesimal foot mass, so it would not answer the heavy-leg question anyway (snippet only).
- Hildebrand 1977 (J Mammal 58:131, asymmetrical gaits) - paywall; not read. Gait-class definitions used here come
  from S10 (Alqaham et al. 2025), which uses Hildebrand-style lags.
- Lee, Bertram & Todhunter 1999 (J Exp Biol 202:3565, trotting dogs) - not opened; search snippet: largest step mean
  fore-aft accelerations ~+-0.18 g, ~0.35 m/s speed change in one step during deliberate speed changes (not
  steady-state surge). Snippet only.


