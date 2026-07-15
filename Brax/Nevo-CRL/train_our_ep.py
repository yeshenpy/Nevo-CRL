'''
CONTINUAL TASK ALLOCATION IN META-POLICY NETWORK VIA SPARSE PROMPTING
'''
import copy
import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
cpu_num = 1
os.environ ['OMP_NUM_THREADS'] = str(cpu_num)
os.environ ['OPENBLAS_NUM_THREADS'] = str(cpu_num)
os.environ ['MKL_NUM_THREADS'] = str(cpu_num)
os.environ ['VECLIB_MAXIMUM_THREADS'] = str(cpu_num)
os.environ ['NUMEXPR_NUM_THREADS'] = str(cpu_num)
# os.environ["TOKENIZERS_PARALLELISM"] = "false"

#import jax
#jax.config.update("jax_platform_name", "cpu")
#import jax
#jax.config.update("jax_log_compiles", True)

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
import itertools
import random
import time

import numpy as np
import wandb
import yaml
from absl import app, flags
from ml_collections import config_flags, ConfigDict

from jaxrl.datasets import ReplayBuffer
from jaxrl.evaluation import evaluate_cl
from jaxrl.utils import Logger
from jaxrl.agents.sac.sac_learner import CoTASPLearner
#from continual_world import TASK_SEQS, get_single_env
from continual_world_brax import TASK_SEQS, get_single_env


FLAGS = flags.FLAGS
flags.DEFINE_string('env_name', 'brax_hc_forgetting', 'Environment name.')
flags.DEFINE_integer('seed', 110, 'Random seed.')
flags.DEFINE_string('base_algo', 'cotasp', 'base learning algorithm')

flags.DEFINE_string('env_type', 'random_init_all', 'The type of env is either deterministic or random_init_all')
flags.DEFINE_boolean('normalize_reward', True, 'Normalize rewards')
flags.DEFINE_integer('eval_episodes', 10, 'Number of episodes used for evaluation.')
flags.DEFINE_integer('log_interval', 200, 'Logging interval.')
flags.DEFINE_integer('eval_interval', 20000, 'Eval interval.')
flags.DEFINE_integer('batch_size', 256, 'Mini batch size.')
flags.DEFINE_integer('updates_per_step', 1, 'Gradient updating per # environment steps.')
flags.DEFINE_integer('buffer_size', int(1e6), 'Size of replay buffer')
flags.DEFINE_integer('max_step', int(1e6), 'Number of training steps for each task')
flags.DEFINE_integer('start_training', int(1e4), 'Number of training steps to start training.')
flags.DEFINE_integer('theta_step', int(990), 'Number of training steps for theta.')
flags.DEFINE_integer('alpha_step', int(10), 'Number of finetune steps for alpha.')

flags.DEFINE_boolean('rnd_explore', True, 'random policy distillation')
flags.DEFINE_integer('distill_steps', int(4e4), 'distillation steps')

flags.DEFINE_integer('start_steps', 100000, 'start steps')

flags.DEFINE_integer('end_steps', 100000, 'start steps')

flags.DEFINE_string('best_type', "mean", 'best_type')


flags.DEFINE_integer('population_size', 5, 'start steps')


flags.DEFINE_boolean('use_critic_pop', False, 'use_critic_pop.')
flags.DEFINE_float('bar', 0.0, 'final_ratio')
flags.DEFINE_integer('k', int(5), 'k')


flags.DEFINE_float('end_ratio', 0.3, 'final_ratio')
flags.DEFINE_integer('reduce_steps', 500000, 'final steps')

flags.DEFINE_float('sample_ratio', 0.1, 'sample_ratio')


flags.DEFINE_float('top_ratio', 0.1, 'top_ratio')


flags.DEFINE_integer('evo_interval', 100000, 'evo interval')

flags.DEFINE_float('mutate_ratio', 0.1, 'mutate_ratio')

flags.DEFINE_float('replace_type', 1, 'mutate_ratio')

flags.DEFINE_float('replace_ratio', 0.5, 'mutate_ratio')


flags.DEFINE_boolean('tqdm', False, 'Use tqdm progress bar.')
flags.DEFINE_string('wandb_mode', 'online', 'Track experiments with Weights and Biases.')
flags.DEFINE_string('wandb_project_name', "CL", "The wandb's project name.")
flags.DEFINE_string('wandb_entity', None, "the entity (team) of wandb's project")
flags.DEFINE_boolean('save_checkpoint', False, 'Save meta-policy network parameters')
flags.DEFINE_string('save_dir', './wandb/CoTASP/logs', 'Logging dir.')

# YAML file path to cotasp's hyperparameter configuration
with open('configs/sac_cotasp.yaml', 'r') as file:
    yaml_dict = yaml.unsafe_load(file)
config_flags.DEFINE_config_dict(
    'config',
    ConfigDict(yaml_dict),
    'Training hyperparameter configuration.',
    lock_config=False
)

def bench_env(env, N=1000):
    # 预热：reset + 1 step（触发编译）
    t = time.time()
    obs = env.reset()
    act = env.action_space.sample()
    obs, r, d, info = env.step(act)
    warmup = time.time() - t

    # 正式计时：忽略 done，强制跑满 N 步
    t = time.time()
    steps = 0
    obs = env.reset()     # 可选：避免 warmup 的 done 状态影响
    while steps < N:
        act = env.action_space.sample()
        obs, r, d, info = env.step(act)
        steps += 1
    run = time.time() - t
    print(f"warmup: {warmup:.3f}s | run: {run:.3f}s | {N/run:.1f} steps/s")
    
    
    
def interact_with_env(env_name, agent_idx, task_id, agent, env, replay_buffer, total_env_steps, one_task_env_step, FLAGS):
    
    
    #t1 = time.time()
    observation, done = env.reset(), False
    #print("reset time", time.time()-t1)
    #t1 = time.time()
    if task_id > 0:
        mask_id = np.random.choice(task_id)
    ep_reward = 0
    ep_length = 0
    broken = False
    #print(agent_idx,"  t1 ", time.time()-t1)
    #t1 = time.time()
    
    print(env_name)
   # bench_env(env, 10000)
   # assert 1==2
    while True:

        if one_task_env_step < FLAGS.start_training:
            # initial exploration strategy proposed in ClonEX-SAC
            if task_id == 0:
                action = env.action_space.sample()
            else:
                # uniform-previous strategy
                action = agent.sample_actions(agent_idx, observation[np.newaxis], mask_id)
                action = np.asarray(action, dtype=np.float32).flatten()
            # default initial exploration strategy
            # action = env.action_space.sample()
        #    print(one_task_env_step, "not use !!!!")
        else:
        #    print(one_task_env_step, "use !!!!")
            action = agent.sample_actions(agent_idx, observation[np.newaxis], task_id)
            action = np.asarray(action, dtype=np.float32).flatten()

        #action = env.action_space.sample()
        
        next_observation, reward, done, info = env.step(action)
        ep_reward += reward
        # print(ep_length, "obs", observation)
        # print(ep_length, "a ", action, reward)
        # counting total environment step
        total_env_steps += 1
        one_task_env_step += 1
        ep_length +=1
        if not done or 'TimeLimit.truncated' in info:
            mask = 1.0
        else:
            mask = 0.0
        
        if "brax_hc" in env_name:
            mask = 1.0
            assert mask == 1.0
        # only for meta-world
        # assert mask == 1.0

        replay_buffer.insert(
            observation, action, reward, mask, float(done), next_observation
        )

        # CRUCIAL step easy to overlook
        observation = next_observation



        if done:
            
            wandb.log({f'training/return': ep_reward, 'global_steps': total_env_steps})
            break
        if one_task_env_step > FLAGS.max_step:
            broken = True
            break
    #time_cost = time.time() -t1
    #print("total time",  time_cost,  ep_length,  ep_length/time_cost)
    # assert  1 == 2
    #print("action type", type(observation), reward, type(action), done)
    return ep_reward, ep_length, total_env_steps, one_task_env_step, broken, ep_reward
from EA import  mutate_best_two, evolution
import os
from sklearn.metrics.pairwise import cosine_similarity


def main(_):
    # config tasks
    seq_tasks = TASK_SEQS[FLAGS.env_name]
    algo_kwargs = dict(FLAGS.config)
    algo = FLAGS.base_algo
    run_name = f"New_Mujoco_Best_type_{FLAGS.best_type}_Maintain_top_3_{FLAGS.replace_ratio}_{FLAGS.top_ratio}_Evo_interval_{FLAGS.evo_interval}_{FLAGS.bar}_{FLAGS.sample_ratio}_{FLAGS.start_steps}_{FLAGS.end_steps}_parallel_pop_size_{FLAGS.population_size}_{FLAGS.start_training}_{FLAGS.env_name}__{algo}"

    env_name = FLAGS.env_name
    if FLAGS.save_checkpoint:
        save_policy_dir = f"logs/saved_actors/{run_name}.json"
        save_dict_dir = f"logs/saved_dicts/{run_name}"
    else:
        save_policy_dir = None
        save_dict_dir = None

    print("!!!", os.path.abspath(FLAGS.save_dir))

    if not os.path.exists(os.path.abspath(FLAGS.save_dir)):
        os.makedirs(os.path.abspath(FLAGS.save_dir))
        print(f"Create dir done.")
    else:
        print(f"Already has the dir.")

    print("Init wandb ...")
    wandb.init(
        project=FLAGS.wandb_project_name,
        entity=FLAGS.wandb_entity,
        sync_tensorboard=True,
        config=FLAGS,
        name=run_name,
        monitor_gym=False,
        save_code=False,
        mode=FLAGS.wandb_mode,
        dir=FLAGS.save_dir
    )
    print("Init wandb Done...")
    wandb.config.update({"algo": algo})

    log = Logger(wandb.run.dir)
    print("???", os.path.abspath(wandb.run.dir))
    # random numpy seeding
    np.random.seed(FLAGS.seed)
    random.seed(FLAGS.seed)

    # initialize SAC agent
    temp_env = get_single_env(
        TASK_SEQS[FLAGS.env_name][0]['task'], FLAGS.seed, 
        randomization=FLAGS.env_type)
    print("emp_env.observation_space.sample()", temp_env.observation_space.sample())

  #  assert  1==2
    print("init agent ")
    if algo == 'cotasp':
        agent = CoTASPLearner(
            FLAGS.population_size,
            FLAGS.use_critic_pop,
            FLAGS.seed,
            temp_env.observation_space.sample()[np.newaxis],
            temp_env.action_space.sample()[np.newaxis], 
            len(seq_tasks),
            **algo_kwargs)
        del temp_env
    else:
        raise NotImplementedError()
    
    '''
    continual learning loop
    '''
    eval_envs = []
    for idx, dict_task in enumerate(seq_tasks):
        eval_envs.append(get_single_env(dict_task['task'], FLAGS.seed, randomization=FLAGS.env_type))

    print("Start training...")

    total_env_steps = 0
    task_encodings = []
    for task_idx, dict_task in enumerate(seq_tasks):
        task_e = agent.task_encoder.encode(dict_task["hint"])[np.newaxis, :]

        task_encodings.append(np.squeeze(task_e))

    task_encodings = np.array(task_encodings)

    # 计算余弦相似度矩阵，结果是一个 (num_tasks, num_tasks) 大小的矩阵
    cosine_sim_matrix = cosine_similarity(task_encodings)

    print("余弦相似度矩阵：")
    print(cosine_sim_matrix)

    total_str = ""

    for task_idx, dict_task in enumerate(seq_tasks):

        one_task_env_step = 0
        '''
        Learning subroutine for the current task
        '''
        print(f'Learning on task {task_idx+1}: {dict_task["task"]} for {FLAGS.max_step} steps')
        # start the current task
        current_mask_pop = agent.start_task(FLAGS.sample_ratio, task_idx, dict_task["hint"])

        if task_idx > 0 and FLAGS.rnd_explore:
            '''
            (Optional) Rand policy distillation for better exploration in the initial stage
            '''
            for i in range(FLAGS.distill_steps):
                batch = replay_buffer.sample(FLAGS.batch_size)
                distill_info = agent.rand_net_distill(task_idx, batch)

                if i % (FLAGS.distill_steps // 10) == 0:
                    print(i, distill_info)
            # reset actor's optimizer
            agent.reset_actor_optimizer()

        # set continual world environment
        env = get_single_env(
            dict_task['task'], FLAGS.seed, randomization=FLAGS.env_type, 
            normalize_reward=FLAGS.normalize_reward
        )
        # reset replay buffer
        replay_buffer = ReplayBuffer(
            env.observation_space, env.action_space, FLAGS.buffer_size or FLAGS.max_step)
        # reset scheduler
       # schedule = itertools.cycle([False]*FLAGS.theta_step + [True]*FLAGS.alpha_step)
        # reset environment
        log_print_nums = 0
        eval_print_nums = 0
        eval_times_record = 0
        reduce_nums = 0
        previous_evo_step = 0
        train_success = [ [] for _ in range(FLAGS.population_size)]



        while True:
            ssss = time.time()
            ttt = time.time()
            if one_task_env_step >= FLAGS.max_step:
                break

            if one_task_env_step - reduce_nums > 50000:
                reduce_nums = one_task_env_step
                if one_task_env_step > FLAGS.start_steps and one_task_env_step < FLAGS.end_steps:
                    batch = replay_buffer.sample(10240)
                    current_mask_pop = agent.reduce_mask(FLAGS.bar, batch, task_idx)
                    print("reduce !!!!!!!!!!!!!!!!!")
                    for agent_idx in range(FLAGS.population_size):
                        print(m_i, "Current index", np.mean(mask))
                        wandb.log({f'training/active_ratio_{agent_idx}': np.mean(current_mask_pop[agent_idx]),
                                   'global_steps': total_env_steps})

            if one_task_env_step - previous_evo_step > FLAGS.evo_interval and  one_task_env_step < 800000:  # and one_task_env_step > FLAGS.start_steps and one_task_env_step < FLAGS.end_steps:
                print("Evo begin ....")
                batch = replay_buffer.sample(10240)

                if FLAGS.best_type == "max":
                    train_fitness = np.array([np.max(record) for record in train_success])
                else:
                    assert FLAGS.best_type == "mean"
                    train_fitness = np.array([np.mean(record[-10:]) for record in train_success])

                for agent_idx in range(FLAGS.population_size):
                    wandb.log({f'training/active_ratio_{agent_idx}': np.mean(current_mask_pop[agent_idx]),'global_steps': total_env_steps})

                agent.trans_all()
                previous_evo_step = one_task_env_step

                current_mask_values = agent.get_current_mask_activate_ratio(FLAGS.bar, batch, task_idx)

                change_ind_index, new_masks, parents_index, swap_number_total, common_masks, uncommon_masks = evolution(FLAGS.top_ratio, current_mask_pop, current_mask_values, train_fitness)

                print("change ind index", change_ind_index, len(new_masks), len(parents_index) , swap_number_total)

                wandb.log({f'training/swap_number': swap_number_total, 'global_steps': total_env_steps})

                for new_mask_id, ind_index in enumerate(change_ind_index):
                    current_mask_pop[ind_index] = copy.deepcopy(new_masks[new_mask_id])

                for m_i, mask in enumerate(current_mask_pop):
                    print(m_i, "Current index", np.mean(mask))
                    wandb.log({f'training/task_{task_idx}_{m_i}_activate_ratio': np.mean(mask),
                               'global_steps': total_env_steps})
                # current_mask_pop = crossover_and_mutation(current_mask_pop,  current_mask_values, train_fitness, FLAGS.mutate_ratio)
                agent.set_new_mask(FLAGS.replace_ratio, task_idx, change_ind_index, new_masks, parents_index, uncommon_masks, common_masks)

                #agent.set_mask(FLAGS.replace_ratio, task_idx, change_ind_index, new_masks, parents_index)
                print("Evo end ....")

                train_success = [[] for _ in range(FLAGS.population_size)]


            train_nums = 0
#            train_fitness = np.zeros([FLAGS.population_size])

            for agent_idx in range(FLAGS.population_size):
                ep_reward, ep_length, total_env_steps, one_task_env_step, broken, success = interact_with_env(env_name, agent_idx, task_idx, agent, env, replay_buffer, total_env_steps, one_task_env_step, FLAGS)
                
                train_success[agent_idx].append(success)
                train_nums +=ep_length
                print("agent_idx", agent_idx, ep_length)
                if broken:
                    print("!!!!!!!!!!!!!!!!!! broken !!!")
                    break



            print(one_task_env_step, "inter time cost",(time.time()-ttt)/train_nums, time.time()-ttt)
            if one_task_env_step >= FLAGS.start_training:
            #if one_task_env_step >= 5000:
                t1 = time.time()
                #for _ in range(1000):

                t1 = time.time()
                t2 = np.zeros(3)
                for _ in range(FLAGS.updates_per_step* train_nums):
                #for _ in range(1000):
                    batch_list = []
                    for agent_idx in range(FLAGS.population_size):
                        batch = replay_buffer.sample(FLAGS.batch_size)
                        batch_list.append(batch)
                        #print("???", np.mean(batch.observations), np.var(batch.observations))
                        # assert 1 == 2
                    if _ == FLAGS.updates_per_step* train_nums -1:
                        record = True
                    else:
                        record = False
                    update_info, tttt = agent.update(task_idx, batch_list, False, record)
                    t2 += tttt
                agent.trans_actor()
                print(train_nums, (time.time() - t1)/(FLAGS.updates_per_step* train_nums), t2/(FLAGS.updates_per_step* train_nums))
                #assert  1== 2
                print("???",one_task_env_step, "Time cost ", time.time() - t1)
                if one_task_env_step - log_print_nums > FLAGS.log_interval:
                    log_print_nums = one_task_env_step
                    for k, v in update_info.items():
                        wandb.log({f'training/{k}': v, 'global_steps': total_env_steps})

            if one_task_env_step - eval_print_nums >  FLAGS.eval_interval or one_task_env_step >= FLAGS.max_step:

                ttt = time.time()

                train_fitness = np.array([np.mean(record[-10:]) for record in train_success])
                eval_print_nums = one_task_env_step


                if eval_times_record % 5 == 0 and eval_times_record!=0 and task_idx == 19:
                    eval_list = range(FLAGS.population_size)
                    Mode_5 = True
                else:
                    Mode_5 = False
                    eval_list = [np.argmax(train_fitness)]
                fitness = np.zeros(FLAGS.population_size)
                #eval_stats = evaluate_cl(agent, eval_envs, FLAGS.eval_episodes)
                all_eval_info = []
                for ind_index in eval_list:
                    eval_stats = evaluate_cl(ind_index, agent, eval_envs, FLAGS.eval_episodes)
                    for k, v in eval_stats.items():
                        wandb.log({f'evaluation_{ind_index}/{k}': v, 'global_steps': total_env_steps})

                    # Update the log with collected data
                    eval_stats['cl_method'] = algo
                    eval_stats['x'] = total_env_steps
                    eval_stats['steps_per_task'] = FLAGS.max_step
                    log.update(eval_stats)
                    all_eval_info.append(eval_stats)
                    fitness[ind_index] = eval_stats['test/deterministic/average_success']

                if Mode_5 is False:
                    best_eval_stats = all_eval_info[0]
                else:
                    best_eval_index=  np.argmax(fitness)
                    best_eval_stats = all_eval_info[best_eval_index]
                    top3_idx = np.argsort(fitness)[-3:][::-1]
                    wandb.log({'evaluation/top_first_index': top3_idx[0],  'evaluation/top_second_index': top3_idx[1],  'evaluation/top_third_index': top3_idx[2], 'global_steps': total_env_steps})
                # best_eval_index=  np.argmax(fitness)
                # best_eval_stats = np.max(fitness) #all_eval_info[best_eval_index]

                for k, v in best_eval_stats.items():
                    wandb.log({f'evaluation/{k}': v, 'global_steps': total_env_steps})
                # for k, v in eval_stats.items():
                #     wandb.log({f'evaluation/{k}': v, 'global_steps': total_env_steps})
                # # Update the log with collected data
                # eval_stats['cl_method'] = algo
                # eval_stats['x'] = total_env_steps
                # eval_stats['steps_per_task'] = FLAGS.max_step
                # log.update(eval_stats)
                eval_times_record +=1
                print("eval time cost", time.time()-ttt)

            print("one epoch ", time.time() - ssss)
        '''
        Updating miscellaneous things
        '''
        print('End of the current task')


        # artifact = wandb.Artifact('policy-network', type='model')
        #
        # artifact.add_file(save_policy_dir)
        # # 将 Artifact 上传到 wandb 服务端
        # wandb.log_artifact(artifact)
        #
        # # 你也可以在上传完成后调用 artifact.wait() 来等待上传完成
        # artifact.wait()
        # print("Save done ....")

        # Eval all instead one
        fitness = np.zeros(FLAGS.population_size)
        # eval_stats = evaluate_cl(agent, eval_envs, FLAGS.eval_episodes)
        all_eval_info = []
        for ind_index in range(FLAGS.population_size):
            eval_stats = evaluate_cl(ind_index, agent, eval_envs, FLAGS.eval_episodes)
            for k, v in eval_stats.items():
                wandb.log({f'evaluation_{ind_index}/{k}': v, 'global_steps': total_env_steps})
            # Update the log with collected data
            eval_stats['cl_method'] = algo
            eval_stats['x'] = total_env_steps
            eval_stats['steps_per_task'] = FLAGS.max_step
            log.update(eval_stats)
            all_eval_info.append(eval_stats)
            fitness[ind_index] = eval_stats['test/deterministic/average_success']

        best_eval_index = np.argmax(fitness)
        best_eval_stats = all_eval_info[best_eval_index]

        for k, v in best_eval_stats.items():
            wandb.log({f'evaluation/{k}': v, 'global_steps': total_env_steps})

        current_mask_str = agent.end_task(np.argmax(fitness), task_idx, save_policy_dir, save_dict_dir)
        total_str += "task id" + str(task_idx) + "\n" + current_mask_str + "\n"


    print(total_str)
    # save log data
    log.save()

    # np.save(f'{wandb.run.dir}/dict_stats.npy', dict_stats)
    wandb.save(log.base_dir + '/progress.csv')
    wandb.save(f'{wandb.run.dir}/dict_stats.npy')



if __name__ == '__main__':
    app.run(main)
