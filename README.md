<p align="center"><img src="docs/apex_banner.png" alt="Apex: a car that learned to drive from sensors and from pixels" width="100%"></p>

<p align="center">
  <a href="https://github.com/MehardeepS30/apex/actions/workflows/tests.yml"><img src="https://github.com/MehardeepS30/apex/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <img src="https://img.shields.io/badge/python-3.13-blue" alt="Python 3.13">
  <img src="https://img.shields.io/badge/PyTorch-2.16-ee4c2c" alt="PyTorch 2.16">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license"></a>
</p>

Apex is a 2D driving simulator where cars teach themselves to race. First a 210-weight network evolved by a genetic algorithm, then PPO agents that drive from nine distance sensors or straight from camera pixels. Every result below is measured on tracks the cars never saw in training.

## ▶ Try it

**[Open the playground](https://mehardeeps30.github.io/apex/)**: draw a track with your mouse or finger and watch the trained cars race it, right in the browser.

[![The playground: draw a track, then race the cars on it](docs/playground.gif)](https://mehardeeps30.github.io/apex/)

The browser runs a line-for-line JavaScript port of the Python simulator. Tests replay Python runs step by step and fail if any car drives differently.

## The podium

Each driver ran the same 78 held-out drives: 50 random loops, 20 random hairpin courses and 4 hand-drawn tracks in both directions ([`results/podium.csv`](results/podium.csv)).

| | driver | sees | trained with | unseen loops | unseen hairpins | hand-drawn drives | all 78 |
|---|---|---|---|---|---|---|---|
| 🥇 | **PPO sensor car** | 10 numbers (9 sensors + speed) | PPO | 50/50 | 20/20 | 8/8 | **100%** |
| 🥈 | **Stage 3 car** | 10 numbers (9 sensors + speed) | genetic algorithm | 48/50 | 19/20 | 8/8 | **96%** |
| 🥉 | **PPO camera car** | 84x84 camera, 4 frames | PPO | 50/50 | 18/20 | 4/8 | **92%** |

The camera car sees nothing but pixels, and it finishes every unseen loop and 18 of 20 hairpin courses. Very narrow roads are its weak spot: all six drives it failed are on roads under 35 px wide, half the width of an ordinary one.

## How it works

![How Apex learns to drive](docs/pipeline_sketch.png)

- **The simulator** (`sim/`) is a top-down arcade car stepped 60 times a second. A track is a handful of control points: walls, checkpoints and the start line are derived from them. A run ends on a crash, after 3 s without progress, or at a time limit set by the track's length.
- **Neuroevolution** (`evo/`, Stages 2–3): 100 cars drive at once in NumPy. The fittest survive, and the rest are bred by crossover and mutation. Training on 4 brand-new random tracks every generation is what makes the cars generalise.
- **PPO** (`rl/`, Stage 4) wraps the simulator as a Gymnasium environment. The reward is progress round the course, minus a penalty for crashing. The sensor car uses a 64-64 network. The camera car uses the classic Atari CNN on the last 4 frames of a camera that rides with the car:

![What the camera car sees](docs/camera_sketch.png)

![The camera car's validation curve](docs/validation_sketch.png)

## Pit notes

- **One track is easy to memorise.** Evolved on the Grand Prix alone, the Stage 2 car finished only 74% of unseen tracks. Four fresh random tracks per generation took it to 100%.
- **Smaller was better.** 8 hidden units (106 weights) finished all 50 unseen loops. The bigger networks I tried did no better.
- **My hand-drawn track broke it.** Its hairpins are far tighter than anything the generator made. The car that finished every unseen loop crashed at the first one, 9% of the way round.
- **Hairpin courses in training fixed it.** The fine-tuned car laps it in 26.8 s, braking hard before every U-turn:

![First try vs after hairpin training](docs/first_try.png)

- **PPO had it easy with sensors.** Given the same 10 numbers, a 64-64 network finishes all 78 drives, hand-drawn track included.
- **Pixels needed gentler training.** The first camera car trained for 5M steps and stalled: 72% of the 78 drives, and only 6 of 20 hairpins. Its PPO updates were too big (KL up to 0.1, a third of samples clipped). A second run with a lower learning rate and fewer parallel environments reached 92% with a checkpoint from 2M steps. The numbers are in [docs/details.md](docs/details.md#stage-4-the-camera-car).

## Run it yourself

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt                 # for GPU training add the CUDA build of PyTorch: GPU_TRAINING.md
python -m pytest                                # simulator, training and export tests
python editor.py tracks/my_track.json           # draw a track
python drive.py tracks/grand_prix.json          # drive it yourself
python play.py models/ppo_sensors.zip tracks/hand_drawn.json   # watch a trained car
python -m tools.podium                          # re-run the podium benchmark
```

To run the playground locally, use `python -m http.server 8765 --directory web` and open http://localhost:8765. The browser tests are `npm test` (Node 22+, no dependencies).

## Limitations

- **One training run per result.** A track or two either way is within run-to-run noise. Repeating each run with 3 seeds is the next step.
- **2D arcade physics.** There's no tyre slip, no other traffic, and only a top-down view.
- **Separate tracks for choosing and for reporting.** Checkpoints were chosen on 30 validation tracks. The podium uses different held-out tracks.

Hyperparameters, the environment and reward, the genetic algorithm, every stage's tables and the repository layout are all in **[docs/details.md](docs/details.md)**.

## License

[MIT](LICENSE) © 2026 Mehardeep Singh
