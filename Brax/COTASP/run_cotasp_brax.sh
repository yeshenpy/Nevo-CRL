CUDA_VISIBLE_DEVICES=0 nohup python train_cotasp.py  --env_name='brax_hum' --seed=1 > ./logs/1.log 2>&1 &

CUDA_VISIBLE_DEVICES=0 nohup python train_cotasp.py --env_name='brax_ant_composition' --seed=1 > ./logs/3.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 nohup python train_cotasp.py --env_name='brax_ant_transfer' --seed=1 > ./logs/5.log 2>&1 &


CUDA_VISIBLE_DEVICES=2 nohup python train_cotasp.py --env_name='brax_ant_forgetting' --seed=1 > ./logs/7.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 nohup python train_cotasp.py --env_name='brax_ant_robustness' --seed=1 > ./logs/9.log 2>&1 &
