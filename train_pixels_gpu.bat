@echo off
call .venv\Scripts\activate
python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available: see GPU_TRAINING.md step 1'; print('GPU:', torch.cuda.get_device_name(0))" || exit /b 1
python -m rl.train_ppo --mode pixels --steps 5000000 --envs 12 --lr 1e-4 --subproc --eval-every 250000 --name ppo_pixels
