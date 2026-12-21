# Training the camera (pixel) car on a GPU

The camera car is a 1.7M-parameter CNN trained with PPO. The CNN runs on the GPU. The simulator and the
camera run on the CPU, one process per environment, so the CPU usually sets the pace.

## 1. One-time setup (Windows, in the apex folder)

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` pulls in the CPU-only build of PyTorch, because stable-baselines3 depends on torch. Remove
it, then install the CUDA build. On https://pytorch.org/get-started/locally/ pick Stable, Windows, Pip,
Python and the newest CUDA version, and run the command it shows:

```
pip uninstall -y torch
pip3 install torch --index-url https://download.pytorch.org/whl/cu135
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

It should print `True` and the GPU's name. If it prints `False`, update the NVIDIA driver and reinstall
PyTorch from that page.

## 2. Check everything works (a few minutes)

```
python -m pytest -q
python -m rl.train_ppo --mode pixels --steps 20000 --envs 4 --subproc --eval-every 20000 --name gpu_check
```

The first line of output should say `PPO pixels on cuda`. On Windows, pytest 9.2 can crash while cleaning
up its temp folder after every test has passed. If it does, add `--basetemp=<any empty folder>`.

## 3. The full run

```
train_pixels_gpu.bat
```

or the same thing by hand:

```
python -m rl.train_ppo --mode pixels --steps 5000000 --envs 12 --lr 1e-4 --subproc --eval-every 250000 --name ppo_pixels
```

- Every 250,000 steps it prints the finish rate on the 30 validation tracks and saves the best policy to
  `runs/ppo_pixels/best.zip`.
- Watch the curves live with `tensorboard --logdir runs` and open http://localhost:6006.
- These are the settings that made the released camera car. With 22 envs and the default learning rate
  (2.5e-4) training ran faster but stalled at a much worse car: see
  [docs/details.md](docs/details.md#stage-4-the-camera-car).
- The best policy came at 2M steps, about 40 minutes in on an i9-14900HX. The scores fell after that, so
  stopping early costs little.
- Ctrl+C stops the run at any time; `best.zip` is kept.

## 4. Watch it, score it, publish it

```
python play.py runs/ppo_pixels/best.zip tracks/hand_drawn.json
python -m rl.benchmark runs/ppo_pixels/best.zip
```

To put a new camera car in the repo:
1. Copy `runs/ppo_pixels/best.zip` to `models/ppo_pixels.zip`.
2. Copy `runs/ppo_pixels/validation.csv` to `results/ppo_pixels_validation.csv`.
3. Refresh the results with `python -m tools.podium` and `python -m tools.make_figures validation banner`.
