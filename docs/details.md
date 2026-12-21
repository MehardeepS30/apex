# Apex in detail

The [README](../README.md) is the short version. This page has the full record: how each stage works, the settings, and every result table. Results for the cars in `models/` can be re-run with `python -m tools.podium` and `python -m evaluation.benchmark`. Numbers for networks that aren't in `models/` (the other sizes and seeds below) and training times for Stages 2 to 4's sensor car are notes from development, and their logs aren't in the repo.

- [The simulator](#the-simulator)
- [Stage 2: neuroevolution on one track](#stage-2-neuroevolution-on-one-track)
- [Stage 3: random tracks, so it drives any track](#stage-3-random-tracks-so-it-drives-any-track)
- [Hairpins: learning the hand-drawn track](#hairpins-learning-the-hand-drawn-track)
- [Stage 4: PPO](#stage-4-ppo)
- [Stage 4: the camera car](#stage-4-the-camera-car)
- [The playground](#the-playground)
- [Repository layout](#repository-layout)

## The simulator

![Driving the Grand Prix](drive.png)

**Car.** A top-down arcade model in pixels and seconds, stepped at a fixed 60 steps a second. It takes two numbers in [-1, 1], throttle and steer: exactly what a neural network outputs. Full throttle accelerates at 220 px/s² up to 260 px/s. Braking is 420 px/s², and once stopped, negative throttle reverses (up to 60 px/s). Steering grip fades out below 60 px/s, so a stopped car can't spin on the spot.

**Tracks.** A track file stores only control points, a road width and whether it loops. A Catmull-Rom spline through the points gives the centerline. The walls sit at half the width on each side, and checkpoint gates every 40 px. Files stay small and editable. Walls turn red in the editor when they fold over themselves, which happens when a curve is tighter than half the road width.

```
python editor.py tracks/my_track.json     click to add points, drag to move, wheel for width, C to close the loop
python drive.py tracks/grand_prix.json    arrows or WASD; V shows the sensor rays
```

**Rules.** Gates only count in order, so cutting across or driving backwards earns nothing. Touching a wall ends the run. A run also ends after 3 s without reaching a new gate, or at a time limit of max(15 s, track length / 45 px/s).

**Sensors.** Nine rays fanned from −90° to +90° around the heading, each up to 220 px long. A reading is the distance to the nearest wall divided by the range: 0 is touching, 1 is clear. The network input is the 9 readings followed by speed as a fraction of top speed, 10 numbers in all. A hand-written driver that looks only at those readings laps both sample tracks (`tests/driving.py`), a good sign that the sensors carry enough information.

![Sensors](sensors.png)

## Stage 2: neuroevolution on one track

![Generation 1 vs generation 60](gen1.gif) ![Best car](best.gif)

Generation 1's best car (left) crashes in the first bends. After 60 generations the best car (right) laps the Grand Prix in 12.2 s, faster than the hand-written centerline follower in the tests (19.9 s).

```
python train.py --track tracks/grand_prix.json --generations 60 --watch
python play.py models/grand_prix_h16.npz tracks/grand_prix.json
```

**How it works.** Each car has its own network: 10 inputs, one hidden layer of 16 tanh units, and 2 tanh outputs, 210 weights stored as one flat vector. All 100 cars drive at once in NumPy (`sim/fleet.py`, checked step for step against the single-car `Race` in the tests), with a spatial grid so each car only checks the walls near it.

**Fitness** is the fraction of the course covered (with partial credit toward the next gate), plus 1 for finishing, plus up to 0.5 more for finishing fast. The top 10 networks carry over unchanged. The other 90 are bred by tournament selection (size 5), uniform crossover and Gaussian mutation (10% of weights, standard deviation 0.1).

**Choosing the network size.** Five sizes, 60 generations each on the Grand Prix:

![Training curves by network size](training.png)

| Hidden layers | Weights | First lap at generation | Best lap |
| --- | --- | --- | --- |
| none (linear) | 22 | 7 | 12.8 s |
| 8 | 106 | 9 and 24 (2 seeds) | 12.5 s |
| 16 | 210 | 12 and 10 (2 seeds) | 12.2 s |
| 16 + 8 | 330 | 10 and 13 (2 seeds) | 12.4 s |
| 32 | 418 | 13 | 12.2 s |

Every size learns this track; even a linear network laps it. But one track is easy to memorise: these networks finish an unseen track only about half the time, whatever their size.

## Stage 3: random tracks, so it drives any track

![The Stage 3 car on the hardest unseen track](unseen_hard.gif)

```
python train.py --random --generations 80
python -m evaluation.benchmark models/any_track_h8.npz
python play.py models/any_track_h8.npz --seed 7 --difficulty 1.0
```

**Random tracks.** `sim/generator.py` places a few points around an ellipse, pulls some inward to make dents, adds a sideways-pushed midpoint between each pair for extra bends, and smooths the result into a loop. Difficulty sets how many bends there are and how sharp. Road width is drawn separately, 50 to 85 px. The same seed always gives the same track, and any candidate whose walls cross is smoothed until they don't, or thrown away.

**Held-out sets.** 50 test tracks (seeds 100000–100049, difficulty spread from 0.3 to 1.0) and 20 validation tracks (seeds 200000–200019). Training seeds come from below 100000, and the code asserts it never draws a held-out seed. A hand-written centerline follower finishes all 50 test tracks at low speed, so every one is drivable.

**Training.** Every generation scores all 100 cars on 4 brand-new tracks. A curriculum starts on gentle tracks and raises the difficulty by 0.1 whenever the best car finishes at least 3 of its 4. Every 10 generations the 10 best networks drive the validation tracks, and the one that finishes most (then fastest) is kept. Test tracks are only ever reported, never used to choose.

| Network | Weights | Unseen tracks finished | Crashes | Grand Prix and sample loop, both directions |
| --- | --- | --- | --- | --- |
| Stage 2 car (trained on the Grand Prix only) | 210 | 74% | 26% | 4 of 4 |
| 8 hidden | 106 | **100%** | 0% | **4 of 4** |
| 16 hidden | 210 | 98% | 2% | 2 of 4 |
| 16 hidden, second seed | 210 | 96% | 4% | 2 of 4 |
| 32 hidden | 418 | 88% | 12% | 2 of 4 |

![Generalisation curves](generalisation.png)

The smallest network did best. The bigger ones all crash at the same tight spot on the Grand Prix, about 70% of the way round, which looks like overfitting to the generator's style of corner.

![Stage 2 vs Stage 3 on the same unseen tracks](stage2_vs_stage3.png)

Six test tracks the Stage 2 car failed: it crashes on all six (top), and the Stage 3 car finishes all six (bottom).

## Hairpins: learning the hand-drawn track

![The hand-drawn track](hand_drawn_track.png)

`tracks/hand_drawn.json` was traced from a pen drawing of just the centerline (`tracks/drawings/hand_drawn.png`). The black pixels were ordered into a loop, lightly smoothed and scaled to the window. Its U-turns are so tight that a road wider than 23 px folds over itself at the first narrow U. So the road is 34 px wide and the tip of that one U was rounded off slightly; every other bend is as drawn.

**First try: no network cleared it.** Every Stage 3 network reached the end of the long straight at full speed and crashed into the first hairpin (9% of the way round), and crashed in the first tight U when reversed (35%). The hairpins (down to about a 12 px radius) were far sharper than anything the loop generator made.

**The fix: hairpin tracks in training.** `generate_track(..., kind="hairpin")` makes switchbacks: a long climb, two to five fingers of tight U-turns (some pinched at the tip), then a sweep back to the start, with roads 26 to 62 px wide. Training alternates loop and hairpin tracks. There are 20 held-out hairpin test tracks and 10 validation ones, and the hand-drawn track was never used for training or for picking a network.

![Unseen hairpin tracks](unseen_hairpins.png)

A 16-unit network trained on the mix for 50 generations, then fine-tuned for 40 more on tighter, pinched hairpins, gives `models/any_track_hairpins_h16.npz`:

| Network | Unseen loop tracks | Unseen hairpin tracks | Grand Prix, sample loop, hand-drawn; both directions |
| --- | --- | --- | --- |
| `any_track_h8` (loops only) | 100% | 0% | 4 of 6 (fails the hand-drawn track both ways) |
| 16 hidden, loops + hairpins | 100% | 90% | 4 of 6 (fails the hand-drawn track both ways) |
| `any_track_hairpins_h16` (fine-tuned) | 96% | 95% | **6 of 6** |

The fine-tuned car laps the hand-drawn track in 26.8 s as drawn and 26.2 s reversed. The trade is two of the 50 loop tracks. A second test track, `tracks/editor_track.json`, was rebuilt from a screenshot of a track drawn in the editor (road 30 px, a long straight into a tight hairpin). `any_track_h8` crashes into that hairpin at 27%, while the hairpin car laps it in 12.2 s (11.5 s reversed).

## Stage 4: PPO

**Environment.** `rl/env.py` wraps the simulator as a Gymnasium environment with `mode="sensors"` (the same 10 numbers) or `mode="pixels"`. Every reset draws a random loop or hairpin track from a pool that keeps being refreshed. Actions are throttle and steer, held for 4 physics steps (15 decisions a second). The reward is progress along the course (a whole lap is worth 10), minus 0.005 per decision, −5 for a crash and +10 for finishing. It passes Gymnasium's environment checker.

**Training.** `rl/train_ppo.py` uses Stable-Baselines3 PPO: learning rate 2.5e-4, 256 steps per env per update, minibatch 512, 4 epochs, clip 0.2, gamma 0.99, GAE 0.95, entropy coefficient 0.01. The sensor car uses a 64-64 tanh MLP (9,925 parameters). Every 250,000 steps the policy drives the 30 validation tracks (20 loops, 10 hairpins), and the best is saved.

**The sensor car** reached 100% of the validation tracks after 200,000 steps (about 5 minutes on a CPU with 8 envs). `models/ppo_sensors.zip` then finished every held-out drive: 50 of 50 loops, 20 of 20 hairpins and all 8 hand-drawn drives.

```
python play.py models/ppo_sensors.zip tracks/hand_drawn.json
python -m rl.benchmark models/ppo_sensors.zip
```

## Stage 4: the camera car

The camera car sees an 84×84 grayscale patch of the track (road white, everything else black) that rides with the car. It's rotated so the car always points up, with most of the view ahead. The last 4 frames are stacked so it can tell its speed. The network is the Atari CNN: 3 convolution layers and a 512-unit layer, 1.69M parameters.

It took two runs on an RTX 4070 Laptop GPU and an i9-14900HX to get a good camera car. The CPU sets the pace, because the CNN keeps the GPU only 10 to 20% busy. Validation curves, console output and training metrics for both are in [`results/`](../results/).

![Validation curves of both runs](validation_sketch.png)

| | Run 1 | Run 2 (released) |
|---|---|---|
| Parallel environments | 22 | 12 |
| Learning rate | 2.5e-4 | 1e-4 |
| Samples and gradient steps per update | 5,632 and 44 | 3,072 and 24 |
| Steps trained | 5M (1.5 hours) | about 3.5M of a planned 5M |
| Kept checkpoint | 4.5M steps | 2M steps (40 minutes in) |
| Validation tracks finished | 73% | **97%** |
| Unseen loops | 47 of 50 | **50 of 50** |
| Unseen hairpin courses | 6 of 20 | **18 of 20** |
| Hand-drawn drives | 3 of 8 | **4 of 8** |

**What went wrong in run 1.** Averages from the training logs ([`ppo_pixels_diagnostics.csv`](../results/ppo_pixels_diagnostics.csv)):

| Steps | 0–0.5M | 0.5–1M | 1–1.5M | 1.5–2M | 2–2.5M | 2.5–3M | 3–3.5M |
|---|---|---|---|---|---|---|---|
| Reward per episode, run 1 | 5.7 | 10.6 | **12.0** | 10.7 | 10.6 | 10.9 | 11.8 |
| Reward per episode, run 2 | 6.2 | 10.6 | 14.4 | **15.8** | 15.4 | 14.9 | 14.4 |
| KL per update, run 1 | 0.016 | 0.029 | 0.043 | 0.052 | 0.051 | 0.054 | 0.070 |
| KL per update, run 2 | 0.007 | 0.012 | 0.015 | 0.017 | 0.020 | 0.024 | 0.026 |
| Samples clipped, run 1 | 16% | 23% | 28% | 30% | 28% | 29% | 31% |
| Samples clipped, run 2 | 7% | 11% | 13% | 14% | 16% | 18% | 19% |

Run 1's reward stalled once each update was moving the policy a long way: KL above 0.04 and close to a third of samples clipped, where about 0.01 to 0.02 and 10 to 20% are typical for PPO. Run 2 took smaller steps and kept improving to 2M steps. Its own updates then grew past a KL of 0.02, and its scores slid. A learning rate that decays over the run is the obvious next thing to try.

Three cautions. Run 2 changed the learning rate and the number of environments together, so the logs can't say which one mattered more. Each run is a single seed. And run 2 was cut off at about 3.5M steps, when the session running it closed, so its last 1.5M steps are unknown.

Validation already separates the two runs (97% against 73%), and the held-out tracks agree.

**Its weak spot: very narrow roads.** All six drives it fails are on roads under 35 px wide: two hairpin courses (28.8 and 32.8 px) and the four hand-drawn drives on 30 to 34 px roads. It isn't hopeless there, since it finishes six other hairpin courses under 35 px, but it never misses on anything wider. On the hand-drawn track it now gets through the first hairpin and crashes at the second, 16% of the way round.

## The playground

`web/` is plain HTML, CSS and JavaScript modules with no dependencies or build step. `web/js/geometry.js`, `track.js`, `car.js`, `sensors.js` and `race.js` port `sim/` line for line. `drivers.js` runs the exported networks: the Stage 3 genomes, and the PPO sensor policy's two tanh layers plus its linear action head, holding each action for 4 physics steps like the environment does.

**Why the browser cars drive exactly like Python.** `python -m tools.export_web_assets fixtures` records Python runs:
- track geometry for six tracks;
- physics under recorded controls (crashes, a stall, a finished lap);
- both drivers on four tracks.

`npm test` replays them in Node and fails if any position drifts by more than 1e-6 px in the first 600 steps, or if any run ends differently. The exported PPO weights are also checked against Stable-Baselines3's own actions (`tests/test_web_export.py`).

The camera car isn't in the playground yet. It would need the browser's canvas to reproduce OpenCV's camera image (polygon fill and area resampling) closely enough that the CNN drives the same, and that check hasn't been built.

**Drawing.** A stroke becomes a loop when its second half comes back within 40 px of its start. It's cut where it comes closest, so drawing past the start doesn't fold the road. Control points are resampled every 60 px, as the track generator does. A road that folds over itself is shown in red and can't be raced. Share links carry the track's points, width and a checksum, so a cut-off link is rejected rather than loading a different track. "Random" picks from 200 pre-generated tracks: the 70 held-out test tracks plus 130 from seeds no training or held-out set uses.

## Repository layout

```
sim/              simulator: geometry, track, car, sensors, race rules, many-car fleet, spatial grid, track generator
evo/              neuroevolution: flat-genome networks, genetic algorithm, random-track training, plots
rl/               Gymnasium environment, camera, PPO training, PPO agent and benchmark
evaluation/       benchmark on the held-out tracks, driving-line pictures
web/              the playground (GitHub Pages): ported simulator, drivers, drawing, page
tools/            web asset export, podium benchmark, README figures, playground GIF
results/          podium.csv/md, the camera car's validation log and console output
models/           trained networks and PPO policies
tracks/           sample tracks and the pen drawing the hand-drawn track was traced from
tests/            pytest suite; tests/web/ holds the Node tests and their Python fixtures
editor.py drive.py play.py train.py render.py   the pygame apps
```
