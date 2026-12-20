# Apex

A 2D track editor and driving sandbox where cars learn to reach the finish, first from distance sensors with neuroevolution, then from a camera image with a CNN trained by PPO.

![Track editor](docs/editor.png)

![Driving](docs/drive.png)

## Status

Stages 1 to 3 are done. Stage 1 is the sandbox: track editor, a car you can drive, wall crashes, checkpoint progress and ray-cast sensors. Stage 2 trains a small neural network to drive from those sensors with a genetic algorithm. Stage 3 trains it on fresh random tracks every generation, and the result finishes **all 50 of 50 held-out tracks it never saw**, plus both hand-drawn tracks in both directions. Stage 4 trains PPO agents: the sensor version already finishes every unseen track, and the camera (CNN) version is ready for a full GPU run.

## Setup (Windows)

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Draw a track

```
python editor.py tracks/my_track.json
```

| Input | Action |
| --- | --- |
| Left click | Add a point, or drag an existing one |
| Right click | Delete a point |
| Mouse wheel | Road width |
| C | Toggle closed loop / open track |
| Z | Undo last point |
| N | Clear |
| S / L | Save / load |
| Esc | Quit |

Walls turn red when they fold over themselves, which happens when a curve is tighter than half the road width.

A track file stores only the control points, the width and whether it loops. The smoothed centerline, walls and checkpoint gates are rebuilt from those, so files stay small and editable.

Two tracks come with it: `tracks/grand_prix.json`, a longer circuit with a back straight, S-bends and two hairpins, and the simpler `tracks/sample_loop.json`.

## Drive a track

```
python drive.py tracks/grand_prix.json
```

| Input | Action |
| --- | --- |
| Up / W | Gas |
| Down / S | Brake, then reverse once stopped |
| Left / A, Right / D | Steer |
| V | Show or hide the sensor rays |
| R | Restart |
| Esc | Quit |

The yellow line is the next checkpoint. Gates only count in order, so cutting across or driving backwards earns nothing. Touching a wall ends the run.

The car is a top-down arcade model in pixels and seconds, stepped at a fixed 60 steps a second. It takes two numbers in [-1, 1], throttle and steer, which is exactly what the neural network will output later. Steering grip fades out near zero speed, so a stopped car can't spin on the spot.

## Sensors

The car sees the walls through 9 rays fanned from -90 to +90 degrees around its heading, each up to 220 px long. A reading is the distance to the nearest wall divided by the range, so 0 is touching and 1 is clear. The rays are drawn red when a wall is close and green when it's far.

`sim.sensors.observe` returns the network input: the 9 readings followed by speed as a fraction of top speed, 10 numbers in all.

A hand-written driver that looks only at those readings (steer away from the closer side, slow down when the road ahead closes in) laps both tracks, which is a good sign that the sensors carry enough information for the network to learn from. It lives in `tests/driving.py` and is only used by the tests.

![Sensors](docs/sensors.png)

## Stage 2: neuroevolution

![Generation 1 vs generation 60](docs/gen1.gif) ![Best car](docs/best.gif)

Generation 1's best car (left) crashes in the first bends. The best car after 60 generations (right) laps the Grand Prix in 12.2 s, faster than the hand-written centerline follower in the tests (19.9 s).

Train, with the live view of every car (the leader is blue, with its sensor rays):

```
python train.py --track tracks/grand_prix.json --generations 60 --watch
```

Leave out `--watch` to train faster. Results go to `runs/<name>/`: `log.csv`, `best.npz` and `first.npz`. Watch a trained network:

```
python play.py models/grand_prix_h16.npz tracks/grand_prix.json
python play.py models/grand_prix_h16.npz tracks/grand_prix.json --gif docs/best.gif
```

![Live training view](docs/training_view.png)

**How it works.** Each car has its own network: 10 inputs (9 sensor readings and speed), one hidden layer of 16 tanh units, and 2 tanh outputs (throttle and steer), 210 weights in all, stored as one flat vector. All 100 cars drive at once in NumPy (`sim/fleet.py`, checked step for step against the single-car `Race` in the tests), with a spatial grid so each car only checks the walls near it. A car stops when it crashes, goes 3 s without reaching a new checkpoint, or hits 40 s.

Fitness is the fraction of the course covered (with partial credit toward the next checkpoint), plus 1 for finishing, plus up to 0.5 more for finishing fast. The top 10 networks carry over unchanged; the other 90 are bred by tournament selection (size 5), uniform crossover and Gaussian mutation (10% of weights, standard deviation 0.1).

**Choosing the network size.** I trained five sizes on the Grand Prix, 60 generations each:

![Training curves by network size](docs/training.png)

| Hidden layers | Weights | First lap at generation | Best lap |
| --- | --- | --- | --- |
| none (linear) | 22 | 7 | 12.8 s |
| 8 | 106 | 9 and 24 (2 seeds) | 12.5 s |
| 16 | 210 | 12 and 10 (2 seeds) | 12.2 s |
| 16 + 8 | 330 | 10 and 13 (2 seeds) | 12.4 s |
| 32 | 418 | 13 | 12.2 s |

Every size learns this track; even a linear network laps it. Sixteen hidden units drove the fastest laps, and doubling to 32 added nothing, so 16 is the default. One track is easy to memorise: the best networks finish an unseen track only about half the time, whatever their size, which is exactly what Stage 3 fixes by training on new random tracks every generation. The size gets revisited there.

## Stage 3: random tracks, so it drives any track

![Stage 3 car on an unseen hard track](docs/unseen_hard.gif)

The car above is driving test track 50, the hardest of the 50 held-out tracks, which it never saw in training.

```
python train.py --random --generations 80
python -m evaluation.benchmark models/any_track_h8.npz
python play.py models/any_track_h8.npz --seed 7 --difficulty 1.0
python play.py models/any_track_hairpins_h16.npz tracks/hand_drawn.json
python play.py tracks/my_track.json          uses any_track_hairpins_h16 by default
python drive.py --seed 7 --difficulty 1.0
```

**Random tracks.** `sim/generator.py` places a few points around an ellipse, pulls some inward to make dents, adds a sideways-pushed midpoint between each pair for extra bends, and smooths the result into a loop. Difficulty (0 to 1, training goes up to 1.2) sets how many bends there are and how sharp. Road width is drawn separately, 50 to 85 px, so wide roads with sharp bends turn up as well as narrow gentle ones. The same seed always gives the same track. Any candidate whose walls cross is smoothed a little at a time until they don't, or thrown away.

**Held-out sets.** 50 test tracks (seeds 100000 to 100049, difficulty spread evenly from 0.3 to 1.0) and 20 validation tracks (seeds 200000 to 200019). Training seeds come from below 100000, and the code asserts it never draws a held-out seed. A hand-written centerline follower finishes all 50 test tracks at low speed, so every one is drivable.

**Training.** Every generation scores all 100 cars on 4 brand-new tracks, so nothing can be memorised. A curriculum starts on gentle tracks and raises the difficulty by 0.1 whenever the best car finishes at least 3 of its 4. Every 10 generations the 10 best networks drive the 20 validation tracks and the one that finishes most (then fastest) is kept as `best.npz`. The test tracks are only ever reported, never used to choose.

**Results on the 50 unseen test tracks.**

| Network | Weights | Unseen tracks finished | Crashes | Hand-drawn tracks (Grand Prix and sample loop, both directions) |
| --- | --- | --- | --- | --- |
| Stage 2 car (trained on the Grand Prix only) | 210 | 74% | 26% | 4 of 4 |
| 8 hidden | 106 | **100%** | 0% | **4 of 4** |
| 16 hidden | 210 | 98% | 2% | 2 of 4 |
| 16 hidden, second seed | 210 | 96% | 4% | 2 of 4 |
| 32 hidden | 418 | 88% | 12% | 2 of 4 |

![Generalisation curves](docs/generalisation.png)

Training on random tracks lifts the unseen-track finish rate from 74% to 96 to 100%. The smallest network did best: 8 hidden units finished every unseen track and is the only Stage 3 network that also laps the Grand Prix both ways. The bigger ones all crash at the same tight spot on the Grand Prix, about 70% of the way round, which looks like overfitting to the generator's style of corner. So `models/any_track_h8.npz` (106 weights) is the default, and `--random` uses 8 hidden units unless you pick another size. These are single training runs; Stage 5 repeats each with 3 seeds.

![Stage 2 vs Stage 3 on the same unseen tracks](docs/stage2_vs_stage3.png)

Six test tracks the Stage 2 car failed. Top: it crashes on all six (red line). Bottom: the Stage 3 car finishes all six (green line).

## Hairpins: learning a hand-drawn track

![The hairpin car lapping the hand-drawn track](docs/hand_drawn_cleared.gif)

![Hand-drawn track](docs/hand_drawn_track.png)

`tracks/hand_drawn.json` was traced from a drawing of just the centerline (`tracks/drawings/hand_drawn.png`): the black pixels were ordered into a loop, lightly smoothed and scaled to the window. Its U-turns are so tight that a road wider than 23 px folds over itself at the first narrow U, so the road is 34 px wide and the tip of that one U was rounded off slightly; every other bend is as drawn.

**First try: no network cleared it.** Driving it as drawn, every Stage 3 network reached the end of the long straight at full speed and crashed into the first hairpin (9% of the way round); reversed, they crashed in the first tight U (35%). Its hairpins (down to about a 12 px radius) were far sharper than anything the loop generator made, and the road was narrower than any training track.

**The fix: hairpin tracks in training.** `generate_track(..., kind="hairpin")` makes switchbacks: a long climb, two to five fingers of tight U-turns (some pinched narrower at the tip), then a sweep back to the start, with roads 26 to 62 px wide, mirrored and reversed at random. Training now alternates loop and hairpin tracks. There are 20 held-out hairpin test tracks and 10 validation ones, all checked drivable by a slow hand-written driver. The hand-drawn track was never used in training or for picking a network.

![Unseen hairpin tracks](docs/unseen_hairpins.png)

A 16-hidden-unit network trained on the mix for 50 generations, then fine-tuned for 40 more on tighter, pinched hairpins (`train.py --random --init ...`), gives `models/any_track_hairpins_h16.npz`:

| Network | Unseen loop tracks | Unseen hairpin tracks | Hand-drawn tracks (Grand Prix, sample loop, yours; both directions) |
| --- | --- | --- | --- |
| `any_track_h8` (loops only) | 100% | 0% | 4 of 6 (fails yours both ways) |
| 16 hidden, loops + hairpins | 100% | 90% | 4 of 6 (fails yours both ways) |
| `any_track_hairpins_h16` (fine-tuned) | 96% | 95% | **6 of 6** |

![Hand-drawn track cleared](docs/hand_drawn_cleared.png)

The fine-tuned car laps the hand-drawn track in 26.8 s as drawn and 26.2 s reversed, braking hard before each hairpin. The trade is two of the 50 loop tracks (100% to 96%). `any_track_h8` stays the best pick for loop circuits; `any_track_hairpins_h16` is the one that handles everything, hairpins included.

A second test track, `tracks/his_editor_track.json`, was rebuilt from a screenshot of a track drawn in the editor (road 30 px, a long straight into a tight hairpin). `any_track_h8` crashes into that hairpin at 27%; `any_track_hairpins_h16` laps it in 12.2 s, and 11.5 s reversed. `play.py` now uses the hairpin car unless you pass another network.

![Editor track: loop-only car vs hairpin car](docs/his_editor_track_result.png)

## Stage 4: PPO, from sensors and from a camera

![What the pixel agent sees](docs/camera_view.png)

The camera agent sees only that: an 84×84 grayscale patch of the track (road white, everything else black) that rides with the car, rotated so the car always points up, with most of the view ahead of it. The last 4 frames are stacked so it can tell its speed.

**Environment.** `rl/env.py` wraps the simulator as a Gymnasium environment with `mode="sensors"` (the same 10 numbers as before) or `mode="pixels"`. Every reset draws a random loop or hairpin track from a pool that keeps being refreshed with new tracks. Actions are throttle and steer, held for 4 physics steps (15 decisions a second). The reward is progress along the course (a whole lap is worth 10), a small cost per step, -5 for a crash and +10 for finishing. It passes Gymnasium's environment checker.

**Training.** `rl/train_ppo.py` uses Stable-Baselines3 PPO (learning rate 2.5e-4, 256 steps per env per update, minibatch 512, 4 epochs, clip 0.2, gamma 0.99, GAE 0.95, entropy 0.01). Sensors use a 64-64 MLP (9,925 parameters); pixels use the Atari CNN (3 conv layers and a 512-unit layer, 1.69M parameters). Every 250,000 steps the policy drives the 30 validation tracks and the best is saved.

**Sanity check: PPO on sensors (CPU, 8 envs).** It reached 100% of the validation tracks after 200,000 steps (about 5 minutes). `models/ppo_sensors.zip` then finished **every** held-out track: 50 of 50 loops, 20 of 20 hairpins, and all 8 hand-drawn drives (Grand Prix, sample loop, both hand-drawn tracks, each both ways).

```
python play.py models/ppo_sensors.zip tracks/hand_drawn.json
python -m rl.benchmark models/ppo_sensors.zip
```

**Camera agent.** A 40,000-step smoke run on the CPU learned something (31% average progress on the validation tracks, up from about 5%) and ran at about 140 steps a second. The full run (5M steps) is for the GPU: see [GPU_TRAINING.md](GPU_TRAINING.md) or run `train_pixels_gpu.bat`.

## Tests

```
python -m pytest
```

## Layout so far

```
sim/geometry.py   spline smoothing, resampling, normals, vectorised segment intersection
sim/track.py      Track: walls, checkpoints, start pose, self-intersection check, JSON save/load
sim/car.py        car physics: throttle, braking, reverse, grip-limited steering, body corners
sim/race.py       one car on one track: crashes, ordered checkpoints, finish, stall and time limits
sim/sensors.py    ray-cast distance sensors and the network's observation vector
sim/fleet.py      many cars at once in NumPy, same rules as Race
sim/grid.py       spatial grid so each car only checks nearby walls
evo/network.py    NumPy MLP with flat genomes, save and load
evo/ga.py         fitness, tournament selection, crossover, mutation
evo/plot.py       training curves from log.csv
train.py          neuroevolution training with an optional live view
play.py           watch a saved network drive, or record a GIF
sim/generator.py  seeded random track generator and the fixed held-out seeds
evo/random_training.py  training on fresh tracks with a curriculum and validation
evaluation/       benchmark on the 50 held-out tracks, driving-line pictures
rl/               Gymnasium env, camera, PPO training, PPO agent and benchmark
models/           trained networks and PPO policies
render.py         Painter: grass and asphalt textures, kerbs on tight corners, checkered start line, car sprite, HUD panel
editor.py         Pygame track editor
drive.py          drive a track with the keyboard
tests/            track, car, race, sensor, fleet, evolution and headless app tests
tracks/           saved tracks
```
