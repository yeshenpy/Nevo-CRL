
CUDA_VISIBLE_DEVICES=0 nohup python train_our_ep.py --env_name='brax_hc_forgetting' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=110 --k=10 --replace_type=1  --best_type="mean" --replace_ratio=1.0  --top_ratio=0.1  --bar=0.005 --sample_ratio=0.25 --start_steps=800000 --end_steps=900000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True     --evo_interval=200000 > ./logs/direct_use_critic1_11.log 2>&1 &


CUDA_VISIBLE_DEVICES=0 nohup python train_our_ep.py --max_step=2000000 --env_name='brax_hum' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=110 --k=10 --replace_type=1  --best_type="mean" --replace_ratio=1.0  --top_ratio=0.1   --bar=0.005 --sample_ratio=0.3 --start_steps=800000 --end_steps=900000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True     --evo_interval=200000 > ./logs/direct_use_critic1_22.log 2>&1 &


CUDA_VISIBLE_DEVICES=2 nohup python train_our_ep.py --env_name='brax_hc_composition' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=110 --k=10 --replace_type=1  --best_type="mean" --replace_ratio=1.0  --top_ratio=0.1  --bar=0.005 --sample_ratio=0.25 --start_steps=800000 --end_steps=900000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True     --evo_interval=200000 > ./logs/direct_use_critic1_22.log 2>&1 &

