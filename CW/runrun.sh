#CUDA_VISIBLE_DEVICES=2 python No_D_alpha_finetue_train_cotasp.py  --env_name='cw10'  --save_dir='./wandb/No_D_alpha_finetue_train_cotasp/logs' > ./logs/direct_use_critic222.log 2>&1 &

#CUDA_VISIBLE_DEVICES=1 nohup python train_random_mask.py  --env_name='cw10'  --sample_ratio=0.05 --save_dir='./wandb/random_version_5/logs' > ./logs/direct_use_critic222.log 2>&1 &

 

#CUDA_VISIBLE_DEVICES=0 nohup python train_cotasp.py --env_name='cw10'  --save_dir='./wandb/cotasp_110/logs' --seed=110  > ./logs/direct_use_critic1_11.log 2>&1 &
#
#
#CUDA_VISIBLE_DEVICES=1 nohup python train_cotasp.py --env_name='cw10'  --save_dir='./wandb/cotasp_220/logs' --seed=220  > ./logs/direct_use_critic1_22.log 2>&1 &
#
#
#CUDA_VISIBLE_DEVICES=2 nohup python train_cotasp.py --env_name='cw10'  --save_dir='./wandb/cotasp_330/logs' --seed=330  > ./logs/direct_use_critic1_33.log 2>&1 &


#CUDA_VISIBLE_DEVICES=0 nohup python train_cotasp.py --env_name='cw10'  --start_training=50000 --save_dir='./wandb/cotasp_1100/logs' --seed=110  > ./logs/direct_use_critic1_33.log 2>&1 &
#
#CUDA_VISIBLE_DEVICES=1 nohup python train_cotasp.py --env_name='cw10'  --start_training=50000 --save_dir='./wandb/cotasp_2200/logs' --seed=220  > ./logs/direct_use_critic1332.log 2>&1 &
##
#CUDA_VISIBLE_DEVICES=2 nohup python train_cotasp.py --env_name='cw10'  --start_training=50000 --save_dir='./wandb/cotasp_3300/logs' --seed=330  > ./logs/direct_use_critic1_33.log 2>&1 &
##



#CUDA_VISIBLE_DEVICES=0 nohup python train_our_ep.py --env_name='cw10' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=110 --k=10 --replace_type=1  --replace_ratio=1.0 --mutate_ratio=0.1 --bar=0.005 --sample_ratio=0.25 --start_steps=600000 --end_steps=800000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True   --reduce_steps=50000  --evo_interval=200000 > ./logs/direct_use_critic1_22.log 2>&1 &
#
#CUDA_VISIBLE_DEVICES=1 nohup python train_our_ep.py --env_name='cw10' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=220 --k=10 --replace_type=1  --replace_ratio=1.0 --mutate_ratio=0.1 --bar=0.005 --sample_ratio=0.25 --start_steps=600000 --end_steps=800000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True   --reduce_steps=50000  --evo_interval=200000 > ./logs/direct_use_critic1_22.log 2>&1 &
#


# 7005 
#CUDA_VISIBLE_DEVICES=0 nohup python train_our_ep.py --env_name='cw10' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=110 --k=10 --replace_type=1  --replace_ratio=1.0 --mutate_ratio=0.1 --bar=0.005 --sample_ratio=0.2 --start_steps=700000 --end_steps=800000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True   --reduce_steps=50000  --evo_interval=50000 > ./logs/direct_use_critic1_22.log 2>&1 &
#
#CUDA_VISIBLE_DEVICES=1 nohup python train_our_ep.py --env_name='cw10' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=220 --k=10 --replace_type=1  --replace_ratio=1.0 --mutate_ratio=0.1 --bar=0.005 --sample_ratio=0.2 --start_steps=700000 --end_steps=800000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True   --reduce_steps=50000  --evo_interval=50000 > ./logs/direct_use_critic1_22.log 2>&1 &
#
#
#
#CUDA_VISIBLE_DEVICES=2 nohup python train_our_ep.py --env_name='cw10' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=110 --k=10 --replace_type=1  --replace_ratio=1.0 --mutate_ratio=0.1 --bar=0.005 --sample_ratio=0.2 --start_steps=700000 --end_steps=800000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True   --reduce_steps=50000  --evo_interval=100000 > ./logs/direct_use_critic1_22.log 2>&1 &
#
#CUDA_VISIBLE_DEVICES=3 nohup python train_our_ep.py --env_name='cw10' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=220 --k=10 --replace_type=1  --replace_ratio=1.0 --mutate_ratio=0.1 --bar=0.005 --sample_ratio=0.2 --start_steps=700000 --end_steps=800000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True   --reduce_steps=50000  --evo_interval=100000 > ./logs/direct_use_critic1_22.log 2>&1 &


# 601 


# 7020


# 7020
#CUDA_VISIBLE_DEVICES=0 nohup python train_our_ep.py --env_name='cw20' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=110 --k=10 --replace_type=1  --best_type="mean" --replace_ratio=1.0  --top_ratio=0.1  --bar=0.005 --sample_ratio=0.25 --start_steps=800000 --end_steps=900000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True     --evo_interval=100000 > ./logs/direct_use_critic1_22.log 2>&1 &
#
#CUDA_VISIBLE_DEVICES=1 nohup python train_our_ep.py --env_name='cw20' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=220 --k=10 --replace_type=1  --best_type="mean" --replace_ratio=1.0  --top_ratio=0.1  --bar=0.005 --sample_ratio=0.25 --start_steps=800000 --end_steps=900000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True     --evo_interval=100000 > ./logs/direct_use_critic1_22.log 2>&1 &



CUDA_VISIBLE_DEVICES=2 nohup python train_our_ep.py --env_name='cw20' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=110 --k=10 --replace_type=1  --best_type="mean" --replace_ratio=1.0  --top_ratio=0.1  --bar=0.0045 --sample_ratio=0.25 --start_steps=800000 --end_steps=900000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True     --evo_interval=200000 > ./logs/direct_use_critic1_21.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 nohup python train_our_ep.py --env_name='cw20' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=220 --k=10 --replace_type=1  --best_type="mean" --replace_ratio=1.0  --top_ratio=0.1  --bar=0.0045 --sample_ratio=0.25 --start_steps=800000 --end_steps=900000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True     --evo_interval=200000 > ./logs/direct_use_critic1_22.log 2>&1 &


CUDA_VISIBLE_DEVICES=3 nohup python train_our_ep.py --env_name='cw20' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=110 --k=10 --replace_type=1  --best_type="mean" --replace_ratio=1.0  --top_ratio=0.1  --bar=0.0055 --sample_ratio=0.25 --start_steps=800000 --end_steps=900000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True     --evo_interval=200000 > ./logs/direct_use_critic1_23.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 nohup python train_our_ep.py --env_name='cw20' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=220 --k=10 --replace_type=1  --best_type="mean" --replace_ratio=1.0  --top_ratio=0.1  --bar=0.0055 --sample_ratio=0.25 --start_steps=800000 --end_steps=900000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True     --evo_interval=200000 > ./logs/direct_use_critic1_24.log 2>&1 &

#
#
#CUDA_VISIBLE_DEVICES=7 nohup python train_our_ep.py --env_name='cw20' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=110 --k=10 --replace_type=1  --best_type="mean" --replace_ratio=1.0  --top_ratio=0.1  --bar=0.005 --sample_ratio=0.25 --start_steps=800000 --end_steps=900000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True     --evo_interval=100000 > ./logs/direct_use_critic1_22.log 2>&1 &
#
#CUDA_VISIBLE_DEVICES=8 nohup python train_our_ep.py --env_name='cw20' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=220 --k=10 --replace_type=1  --best_type="mean" --replace_ratio=1.0  --top_ratio=0.1  --bar=0.005 --sample_ratio=0.25 --start_steps=800000 --end_steps=900000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True     --evo_interval=100000 > ./logs/direct_use_critic1_22.log 2>&1 &
#


#
#CUDA_VISIBLE_DEVICES=6 nohup python train_our_ep.py --env_name='cw20' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=110 --k=10 --replace_type=1  --best_type="mean" --replace_ratio=1.0  --top_ratio=0.1  --bar=0.005 --sample_ratio=0.25 --start_steps=800000 --end_steps=900000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True     --evo_interval=250000 > ./logs/direct_use_critic1_22.log 2>&1 &
#
#CUDA_VISIBLE_DEVICES=7 nohup python train_our_ep.py --env_name='cw20' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=220 --k=10 --replace_type=1  --best_type="mean" --replace_ratio=1.0  --top_ratio=0.1  --bar=0.005 --sample_ratio=0.25 --start_steps=800000 --end_steps=900000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True     --evo_interval=250000 > ./logs/direct_use_critic1_22.log 2>&1 &


#CUDA_VISIBLE_DEVICES=4 nohup python train_our_ep.py --env_name='cw20' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=110 --k=10 --replace_type=1  --best_type="max" --replace_ratio=1.0  --top_ratio=0.05  --bar=0.005 --sample_ratio=0.25 --start_steps=700000 --end_steps=800000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True     --evo_interval=200000 > ./logs/direct_use_critic1_22.log 2>&1 &
#
#CUDA_VISIBLE_DEVICES=5 nohup python train_our_ep.py --env_name='cw20' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=220 --k=10 --replace_type=1  --best_type="max" --replace_ratio=1.0   --top_ratio=0.05   --bar=0.005 --sample_ratio=0.25 --start_steps=700000 --end_steps=800000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True     --evo_interval=200000 > ./logs/direct_use_critic1_22.log 2>&1 &
#
#
#CUDA_VISIBLE_DEVICES=6 nohup python train_our_ep.py --env_name='cw20' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=110 --k=10 --replace_type=1  --best_type="max" --replace_ratio=1.0  --top_ratio=0.05  --bar=0.005 --sample_ratio=0.25 --start_steps=700000 --end_steps=800000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True     --evo_interval=50000 > ./logs/direct_use_critic1_22.log 2>&1 &
#
#CUDA_VISIBLE_DEVICES=7 nohup python train_our_ep.py --env_name='cw20' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=220 --k=10 --replace_type=1  --best_type="max" --replace_ratio=1.0   --top_ratio=0.05   --bar=0.005 --sample_ratio=0.25 --start_steps=700000 --end_steps=800000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True     --evo_interval=50000 > ./logs/direct_use_critic1_22.log 2>&1 &

#
## 7001
#
#CUDA_VISIBLE_DEVICES=0 nohup python train_our_ep.py --env_name='cw20' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=110 --k=10 --replace_type=1  --best_type="mean" --replace_ratio=1.0  --top_ratio=0.1  --bar=0.005 --sample_ratio=0.25 --start_steps=700000 --end_steps=800000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True     --evo_interval=50000 > ./logs/direct_use_critic1_22.log 2>&1 &
#
#CUDA_VISIBLE_DEVICES=1 nohup python train_our_ep.py --env_name='cw20' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=220 --k=10 --replace_type=1  --best_type="mean" --replace_ratio=1.0   --top_ratio=0.1   --bar=0.005 --sample_ratio=0.25 --start_steps=700000 --end_steps=800000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True     --evo_interval=50000 > ./logs/direct_use_critic1_22.log 2>&1 &
#
#
#CUDA_VISIBLE_DEVICES=0 nohup python train_our_ep.py --env_name='cw20' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=110 --k=10 --replace_type=1  --best_type="mean" --replace_ratio=1.0  --top_ratio=0.2  --bar=0.005 --sample_ratio=0.25 --start_steps=700000 --end_steps=800000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True     --evo_interval=50000 > ./logs/direct_use_critic1_22.log 2>&1 &
#
#CUDA_VISIBLE_DEVICES=1 nohup python train_our_ep.py --env_name='cw20' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=220 --k=10 --replace_type=1  --best_type="mean" --replace_ratio=1.0   --top_ratio=0.2   --bar=0.005 --sample_ratio=0.25 --start_steps=700000 --end_steps=800000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True     --evo_interval=50000 > ./logs/direct_use_critic1_22.log 2>&1 &
#
#
#
#
## 601
#
#CUDA_VISIBLE_DEVICES=0 nohup python train_our_ep.py --env_name='cw20' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=110 --k=10 --replace_type=1  --best_type="max" --replace_ratio=1.0  --top_ratio=0.1  --bar=0.005 --sample_ratio=0.25 --start_steps=700000 --end_steps=800000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True     --evo_interval=200000 > ./logs/direct_use_critic1_22.log 2>&1 &
#
#CUDA_VISIBLE_DEVICES=1 nohup python train_our_ep.py --env_name='cw20' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=220 --k=10 --replace_type=1  --best_type="max" --replace_ratio=1.0   --top_ratio=0.1   --bar=0.005 --sample_ratio=0.25 --start_steps=700000 --end_steps=800000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True     --evo_interval=200000 > ./logs/direct_use_critic1_22.log 2>&1 &
#
#
#CUDA_VISIBLE_DEVICES=0 nohup python train_our_ep.py --env_name='cw20' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=110 --k=10 --replace_type=1  --best_type="max" --replace_ratio=1.0  --top_ratio=0.1  --bar=0.005 --sample_ratio=0.25 --start_steps=700000 --end_steps=800000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True     --evo_interval=50000 > ./logs/direct_use_critic1_22.log 2>&1 &
#
#CUDA_VISIBLE_DEVICES=1 nohup python train_our_ep.py --env_name='cw20' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=220 --k=10 --replace_type=1  --best_type="max" --replace_ratio=1.0   --top_ratio=0.1   --bar=0.005 --sample_ratio=0.25 --start_steps=700000 --end_steps=800000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True     --evo_interval=50000 > ./logs/direct_use_critic1_22.log 2>&1 &
#
#
#
## 7006
#
#
#CUDA_VISIBLE_DEVICES=0 nohup python train_our_ep.py --env_name='cw20' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=110 --k=10 --replace_type=1  --best_type="max" --replace_ratio=1.0  --top_ratio=0.2  --bar=0.005 --sample_ratio=0.25 --start_steps=700000 --end_steps=800000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True     --evo_interval=200000 > ./logs/direct_use_critic1_22.log 2>&1 &
#
#CUDA_VISIBLE_DEVICES=1 nohup python train_our_ep.py --env_name='cw20' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=220 --k=10 --replace_type=1  --best_type="max" --replace_ratio=1.0   --top_ratio=0.2   --bar=0.005 --sample_ratio=0.25 --start_steps=700000 --end_steps=800000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True     --evo_interval=200000 > ./logs/direct_use_critic1_22.log 2>&1 &
#
#
## 211
#
#CUDA_VISIBLE_DEVICES=0 nohup python train_our_ep.py --env_name='cw20' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=110 --k=10 --replace_type=1  --best_type="max" --replace_ratio=1.0  --top_ratio=0.2  --bar=0.005 --sample_ratio=0.25 --start_steps=700000 --end_steps=800000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True     --evo_interval=50000 > ./logs/direct_use_critic1_22.log 2>&1 &
#
#CUDA_VISIBLE_DEVICES=1 nohup python train_our_ep.py --env_name='cw20' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=220 --k=10 --replace_type=1  --best_type="max" --replace_ratio=1.0   --top_ratio=0.2   --bar=0.005 --sample_ratio=0.25 --start_steps=700000 --end_steps=800000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True     --evo_interval=50000 > ./logs/direct_use_critic1_22.log 2>&1 &
#



#
## 7020
#
#
#CUDA_VISIBLE_DEVICES=0 nohup python train_our_ep.py --env_name='cw10' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=110 --k=10 --replace_type=1  --replace_ratio=0.9 --mutate_ratio=0.1 --bar=0.005 --sample_ratio=0.2 --start_steps=700000 --end_steps=800000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True   --reduce_steps=50000  --evo_interval=50000 > ./logs/direct_use_critic1_22.log 2>&1 &
#
#CUDA_VISIBLE_DEVICES=1 nohup python train_our_ep.py --env_name='cw10' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=220 --k=10 --replace_type=1  --replace_ratio=0.9 --mutate_ratio=0.1 --bar=0.005 --sample_ratio=0.2 --start_steps=700000 --end_steps=800000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True   --reduce_steps=50000  --evo_interval=50000 > ./logs/direct_use_critic1_22.log 2>&1 &
#
#
#
#CUDA_VISIBLE_DEVICES=2 nohup python train_our_ep.py --env_name='cw10' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=110 --k=10 --replace_type=1  --replace_ratio=0.9 --mutate_ratio=0.1 --bar=0.005 --sample_ratio=0.2 --start_steps=700000 --end_steps=800000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True   --reduce_steps=50000  --evo_interval=100000 > ./logs/direct_use_critic1_22.log 2>&1 &
#
#CUDA_VISIBLE_DEVICES=3 nohup python train_our_ep.py --env_name='cw10' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=220 --k=10 --replace_type=1  --replace_ratio=0.9 --mutate_ratio=0.1 --bar=0.005 --sample_ratio=0.2 --start_steps=700000 --end_steps=800000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True   --reduce_steps=50000  --evo_interval=100000 > ./logs/direct_use_critic1_22.log 2>&1 &
#
#
#
#
#CUDA_VISIBLE_DEVICES=4 nohup python train_our_ep.py --env_name='cw10' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=110 --k=10 --replace_type=1  --replace_ratio=0.7 --mutate_ratio=0.1 --bar=0.005 --sample_ratio=0.2 --start_steps=700000 --end_steps=800000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True   --reduce_steps=50000  --evo_interval=50000 > ./logs/direct_use_critic1_22.log 2>&1 &
#
#CUDA_VISIBLE_DEVICES=5 nohup python train_our_ep.py --env_name='cw10' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=220 --k=10 --replace_type=1  --replace_ratio=0.7 --mutate_ratio=0.1 --bar=0.005 --sample_ratio=0.2 --start_steps=700000 --end_steps=800000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True   --reduce_steps=50000  --evo_interval=50000 > ./logs/direct_use_critic1_22.log 2>&1 &
#
#
#CUDA_VISIBLE_DEVICES=6 nohup python train_our_ep.py --env_name='cw10' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=110 --k=10 --replace_type=1  --replace_ratio=0.7 --mutate_ratio=0.1 --bar=0.005 --sample_ratio=0.2 --start_steps=700000 --end_steps=800000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True   --reduce_steps=50000  --evo_interval=100000 > ./logs/direct_use_critic1_22.log 2>&1 &
#
#CUDA_VISIBLE_DEVICES=7 nohup python train_our_ep.py --env_name='cw10' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=220 --k=10 --replace_type=1  --replace_ratio=0.7 --mutate_ratio=0.1 --bar=0.005 --sample_ratio=0.2 --start_steps=700000 --end_steps=800000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True   --reduce_steps=50000  --evo_interval=100000 > ./logs/direct_use_critic1_22.log 2>&1 &
#
#
## 7001
#
#
#CUDA_VISIBLE_DEVICES=0 nohup python train_our_ep.py --env_name='cw10' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=110 --k=10 --replace_type=1  --replace_ratio=0.99 --mutate_ratio=0.1 --bar=0.005 --sample_ratio=0.2 --start_steps=700000 --end_steps=800000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True   --reduce_steps=50000  --evo_interval=50000 > ./logs/direct_use_critic1_22.log 2>&1 &
#
#CUDA_VISIBLE_DEVICES=1 nohup python train_our_ep.py --env_name='cw10' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=220 --k=10 --replace_type=1  --replace_ratio=0.99 --mutate_ratio=0.1 --bar=0.005 --sample_ratio=0.2 --start_steps=700000 --end_steps=800000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True   --reduce_steps=50000  --evo_interval=50000 > ./logs/direct_use_critic1_22.log 2>&1 &
#
#
#
#CUDA_VISIBLE_DEVICES=2 nohup python train_our_ep.py --env_name='cw10' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=110 --k=10 --replace_type=1  --replace_ratio=0.99 --mutate_ratio=0.1 --bar=0.005 --sample_ratio=0.2 --start_steps=700000 --end_steps=800000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True   --reduce_steps=50000  --evo_interval=100000 > ./logs/direct_use_critic1_22.log 2>&1 &
#
#CUDA_VISIBLE_DEVICES=3 nohup python train_our_ep.py --env_name='cw10' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=220 --k=10 --replace_type=1  --replace_ratio=0.99 --mutate_ratio=0.1 --bar=0.005 --sample_ratio=0.2 --start_steps=700000 --end_steps=800000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True   --reduce_steps=50000  --evo_interval=100000 > ./logs/direct_use_critic1_22.log 2>&1 &
#
#
#
## 7006
#
#
#
#CUDA_VISIBLE_DEVICES=0 nohup python train_our_ep.py --env_name='cw10' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=110 --k=10 --replace_type=1  --replace_ratio=0.5 --mutate_ratio=0.1 --bar=0.005 --sample_ratio=0.2 --start_steps=700000 --end_steps=800000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True   --reduce_steps=50000  --evo_interval=50000 > ./logs/direct_use_critic1_22.log 2>&1 &
#
#CUDA_VISIBLE_DEVICES=1 nohup python train_our_ep.py --env_name='cw10' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=220 --k=10 --replace_type=1  --replace_ratio=0.5 --mutate_ratio=0.1 --bar=0.005 --sample_ratio=0.2 --start_steps=700000 --end_steps=800000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True   --reduce_steps=50000  --evo_interval=50000 > ./logs/direct_use_critic1_22.log 2>&1 &
#
#
## 211
#
#CUDA_VISIBLE_DEVICES=0 nohup python train_our_ep.py --env_name='cw10' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=110 --k=10 --replace_type=1  --replace_ratio=0.5 --mutate_ratio=0.1 --bar=0.005 --sample_ratio=0.2 --start_steps=700000 --end_steps=800000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True   --reduce_steps=50000  --evo_interval=100000 > ./logs/direct_use_critic1_22.log 2>&1 &
#
#CUDA_VISIBLE_DEVICES=1 nohup python train_our_ep.py --env_name='cw10' --start_training=10000 --save_dir='./wandb/cotasp_6/logs' --seed=220 --k=10 --replace_type=1  --replace_ratio=0.5 --mutate_ratio=0.1 --bar=0.005 --sample_ratio=0.2 --start_steps=700000 --end_steps=800000 --end_ratio=0.0 --population_size=5 --use_critic_pop=True   --reduce_steps=50000  --evo_interval=100000 > ./logs/direct_use_critic1_22.log 2>&1 &







#CUDA_VISIBLE_DEVICES=2 nohup python train_ours.py --env_name='cw10'  --start_training=10000 --save_dir='./wandb/cotasp_8/logs' --seed=110 --bar=0.1 --start_steps=0 --end_steps=10000 --end_ratio=0.0 > ./logs/direct_use_critic1_22.log 2>&1 &
#
#CUDA_VISIBLE_DEVICES=3 nohup python train_ours.py --env_name='cw10'  --start_training=10000 --save_dir='./wandb/cotasp_9/logs' --seed=220 --bar=0.1 --start_steps=0 --end_steps=10000 --end_ratio=0.0 > ./logs/direct_use_critic1_44.log 2>&1 &
##

#CUDA_VISIBLE_DEVICES=3 nohup python train_TD_embedding.py --env_name='cw10' --latent_dim=25  --use_avg_norm=False --reset_encoder=True  --save_dir='./wandb/cotasp_false_false/logs' --seed=110  > ./logs/direct_use_critic1_11.log 2>&1 &


#CUDA_VISIBLE_DEVICES=3 nohup python train_reset_critic_cotasp.py --env_name='cw10'  --reset_type=1 --seed=220 --save_dir='./wandb/reset_1_220_random_version/logs' > ./logs/direct_use_critic2_22.log 2>&1 &
#
#
#
#CUDA_VISIBLE_DEVICES=0 nohup python train_reset_critic_cotasp.py --env_name='cw10'  --reset_type=2 --seed=110 --save_dir='./wandb/reset_2_110_random_version/logs' > ./logs/direct_use_critic1_55.log 2>&1 &
#
#
#
#CUDA_VISIBLE_DEVICES=1 nohup python train_reset_critic_cotasp.py --env_name='cw10'  --reset_type=2 --seed=220 --save_dir='./wandb/reset_2_220_random_version/logs' > ./logs/direct_use_critic2_110.log 2>&1 &

