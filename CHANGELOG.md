# Changelog

## [1.0.0] - 2026-12-21

First public release.

### Simulator and neuroevolution (Stages 1–3)
- Track editor, keyboard driving, arcade car physics at 60 Hz, ordered checkpoints, ray-cast sensors.
- Genetic algorithm over flat-genome networks, 100 cars simulated at once in NumPy.
- Random loop and hairpin track generators with fixed held-out test and validation seeds.
- Stage 3 cars: `any_track_h8` (100% of 50 unseen loops) and `any_track_hairpins_h16` (96% loops, 95% hairpins, all hand-drawn drives).

### PPO (Stage 4)
- Gymnasium environment with sensor and camera observations.
- PPO sensor car: every held-out drive finished.
- PPO camera car: every unseen loop and 90% of unseen hairpins, after a second training run with smaller updates.

### Playground and repository
- Browser playground on GitHub Pages: draw a track, race the trained cars, share tracks as links.
- JavaScript port of the simulator, checked step by step against Python fixtures in CI.
- Podium benchmark, notebook-style README figures, playground GIF.
