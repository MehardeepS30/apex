# Stage 4: training the camera (pixel) driver on your GPU

The pixel agent is a 1.7M-parameter CNN trained with PPO. The CNN runs on the
GPU; the simulator and the camera run on the CPU, one process per environment.

## 1. One-time setup (Windows, in the apex folder)

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Install the CUDA build of PyTorch. Open https://pytorch.org/get-started/locally/,
pick Stable, Windows, Pip, Python and the newest CUDA version listed, and run
the command it shows. Then check that the GPU is visible:

```
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

It should print `True` and your RTX 4070. If it prints `False`, update the
NVIDIA driver and reinstall PyTorch with the command from that page.

## 2. Check everything works (about a minute)

```
python -m pytest -q
python -m rl.train_ppo --mode pixels --steps 20000 --envs 4 --subproc --eval-every 20000 --name gpu_check
```

The first line of output should say `PPO pixels on cuda`.

## 3. The full run

```
train_pixels_gpu.bat
```

or the same thing by hand:

```
python -m rl.train_ppo --mode pixels --steps 5000000 --envs 12 --subproc --eval-every 250000 --name ppo_pixels
```

- Every 250,000 steps it prints the finish rate on the 30 validation tracks and
  saves the best policy to `runs/ppo_pixels/best.zip`.
- Watch the curves live: `tensorboard --logdir runs` and open http://localhost:6006
- Set `--envs` to about the number of CPU cores minus 2. The CPU, not the GPU,
  usually sets the speed; the summary at the end prints steps per second.
- You can stop with Ctrl+C at any time; `best.zip` is kept.

## 4. Watch it and score it

```
python play.py runs/ppo_pixels/best.zip tracks/hand_drawn.json
python -m rl.benchmark runs/ppo_pixels/best.zip
```

Send me `runs/ppo_pixels/validation.csv` and `best.zip` and I'll fold the
results into the comparison for Stage 5.
