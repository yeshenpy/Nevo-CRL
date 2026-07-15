<p align="center">
  <img src="assets/nevo-crl-logo-v5.png" width="600" alt="Nevo-CRL logo">
</p>

# 🧬 Nevo-CRL: Neuro-evolutionary Continual Reinforcement Learning

**(ICML 2026 Spotlight)** The official implementation of **Neuro-evolutionary Continual Reinforcement Learning**. [[Paper]](https://openreview.net/forum?id=Hv0jK8xYcT)

Nevo-CRL is a continual reinforcement learning method inspired by the way biological brains reuse and protect neural circuits. It maintains a fixed-capacity monolithic policy network and learns a task-specific sparse connectivity pattern for every task through neuro-evolutionary optimization.

Specifically, Nevo-CRL contributes as follows:

- :brain: Maintains one fixed-capacity policy network for a continually growing task stream.
- :dna: Builds a population of task-specific masks and evolves the policy connectivity for each new task.
- :lock: Stores the best mask and freezes its activated neurons to prevent catastrophic forgetting.
- :repeat: Reuses neurons from previously acquired skills according to task-semantic similarity.
- :recycle: Uses importance-guided crossover and pruning to optimize connectivity and recycle low-activity neurons.

**Nevo-CRL = mask population + semantic neuron reuse + importance-guided crossover + pruning and recycling.**

This repository provides two independent experiment setups:

- `CW/`: Nevo-CRL on Continual World.
- `Brax/`: Nevo-CRL and customized Brax locomotion tasks.

## 🙏 Citation

If you find the paper or this repository useful, please consider giving the project a star and citing our work:

```bibtex
@inproceedings{li2026nevo,
  title     = {Neuro-evolutionary Continual Reinforcement Learning},
  author    = {Li, Pengyi and Tang, Hongyao and Yuan, Yifu and Zheng, Yan and Xu, Xin and Hao, Jianye},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  year      = {2026},
  url       = {https://openreview.net/forum?id=Hv0jK8xYcT}
}
```

## 🛠️ Instructions

The CW and Brax benchmarks rely on different environment stacks, so we recommend creating the two Conda environments separately. The supplied files preserve the Python 3.8, JAX 0.3.17, JAXLIB 0.3.15, and CUDA 11 stack used by this codebase.

> [!IMPORTANT]
> The JAX and JAXLIB patch versions intentionally differ. JAX 0.3.17 officially paired its CUDA 11 installation with JAXLIB 0.3.15, and the legacy Brax 0.0.13 code in this repository depends on APIs removed from modern JAX/Brax releases. Do not upgrade either package independently.

First, clone the repository:

```bash
git clone https://github.com/yeshenpy/Nevo-CRL.git
cd Nevo-CRL
```

### Continual World

Continual World requires MuJoCo 2.0 and the system libraries required by `mujoco-py`.

Create and activate the CW environment from the repository root:

```bash
conda env create -f CW/environment.yml
conda activate nevo-crl-cw
```

Then run Nevo-CRL from `CW/`:

```bash
cd CW

CUDA_VISIBLE_DEVICES=0 python train_our_ep.py \
  --env_name=cw20 \
  --seed=110 \
  --start_training=10000 \
  --k=10 \
  --replace_type=1 \
  --best_type=mean \
  --replace_ratio=1.0 \
  --top_ratio=0.1 \
  --bar=0.0045 \
  --sample_ratio=0.25 \
  --start_steps=800000 \
  --end_steps=900000 \
  --end_ratio=0.0 \
  --population_size=5 \
  --use_critic_pop=True \
  --evo_interval=200000 \
  --wandb_mode=offline \
  --save_dir=./wandb/cw20
```

The available CW configurations are:

| `--env_name` | Task sequence |
|---|---|
| `cw10` | Ten Continual World tasks in the order below |
| `cw20` | `cw10` repeated twice |

```text
hammer-v1 → push-wall-v1 → faucet-close-v1 → push-back-v1 → stick-pull-v1
→ handle-press-side-v1 → push-v1 → shelf-place-v1 → window-close-v1
→ peg-unplug-side-v1
```

### Brax

The customized locomotion environments use the legacy `brax==0.0.13` API.

Create and activate the Brax environment from the repository root:

```bash
conda env create -f Brax/environment.yml
conda activate nevo-crl-brax
```

Then run Nevo-CRL from `Brax/Nevo-CRL/`:

```bash
cd Brax/Nevo-CRL

CUDA_VISIBLE_DEVICES=0 python train_our_ep.py \
  --env_name=brax_hc_forgetting \
  --seed=110 \
  --start_training=10000 \
  --k=10 \
  --replace_type=1 \
  --best_type=mean \
  --replace_ratio=1.0 \
  --top_ratio=0.1 \
  --bar=0.005 \
  --sample_ratio=0.25 \
  --start_steps=800000 \
  --end_steps=900000 \
  --end_ratio=0.0 \
  --population_size=5 \
  --use_critic_pop=True \
  --evo_interval=200000 \
  --wandb_mode=offline \
  --save_dir=./wandb/brax_hc_forgetting
```

The supplied JAXLIB wheel targets Linux x86-64, CPython 3.8, CUDA 11, and cuDNN 8.2.

## 🧩 Brax Task Configurations

### Ready-to-run sequences

Select any sequence below with `--env_name`. An `× 2` sequence runs the listed four tasks twice, while `× 4` repeats the listed pair four times.

| `--env_name` | Ordered task variants |
|---|---|
| `brax_hc_forgetting` | `[hugefoot, moon, carry_stuff, rainfall] × 2` |
| `brax_hc_transfer` | `[carry_stuff_hugegravity, moon, defective_module, hugefoot_rainfall] × 2` |
| `brax_hc_robustness` | `[normal, inverted_actions] × 4` |
| `brax_hc_composition` | `[tinyfoot, moon, carry_stuff_hugegravity, tinyfoot_moon] × 2` |
| `brax_ant_forgetting` | `[normal, hugefoot, rainfall, moon] × 2` |
| `brax_ant_transfer` | `[disabled_first_diagonal, disabled_second_diagonal, disabled_forefeet, disabled_backfeet] × 2` |
| `brax_ant_robustness` | `[normal, inverted_actions] × 4` |
| `brax_ant_composition` | `[disabled_hard1, disabled_hard2, disabled_forefeet, disabled_backfeet] × 2` |
| `brax_hum` | `[normal, moon, carrystuff, tinyfeet]` |
| `brax_hum_forgetting` | `[tinyfeet, moon, carrystuff, normal] × 2` |
| `brax_hum_transfer` | `[carrystuff, moon, tinyfeet, normal] × 2` |

### Available environment variants

The code contains **26 configurable Brax variants**: 11 HalfCheetah tasks, 11 Ant tasks, and 4 Humanoid tasks.

#### HalfCheetah

| Task ID | Environment change |
|---|---|
| `halfcheetah/normal` | Nominal physics |
| `halfcheetah/carry_stuff` | Torso mass and collider radius multiplied by `4.0` |
| `halfcheetah/carry_stuff_hugegravity` | `carry_stuff` with gravity multiplied by `1.5` |
| `halfcheetah/defective_module` | A fixed 50% observation mask |
| `halfcheetah/hugefoot` | Foot mass and collider radius multiplied by `1.5` |
| `halfcheetah/hugefoot_rainfall` | `hugefoot` with friction multiplied by `0.4` |
| `halfcheetah/inverted_actions` | All six action dimensions multiplied by `-1` |
| `halfcheetah/moon` | Gravity multiplied by `0.15` |
| `halfcheetah/tinyfoot` | Foot mass and collider radius multiplied by `0.5` |
| `halfcheetah/tinyfoot_moon` | `tinyfoot` with gravity multiplied by `0.15` |
| `halfcheetah/rainfall` | Friction multiplied by `0.4` |

#### Ant

| Task ID | Environment change |
|---|---|
| `ant/normal` | Nominal physics |
| `ant/hugefoot` | Terminal leg-segment mass and collider radius multiplied by `1.5` |
| `ant/moon` | Gravity multiplied by `0.7` |
| `ant/rainfall` | Friction multiplied by `0.375` |
| `ant/disabled_hard1` | Action dimensions `2–7` disabled |
| `ant/disabled_hard2` | Action dimensions `0–1` and `4–7` disabled |
| `ant/disabled_forefeet` | Action dimensions `0–3` disabled |
| `ant/disabled_backfeet` | Action dimensions `4–7` disabled |
| `ant/disabled_first_diagonal` | Action dimensions `0–1` and `4–5` disabled |
| `ant/disabled_second_diagonal` | Action dimensions `2–3` and `6–7` disabled |
| `ant/inverted_actions` | All eight action dimensions multiplied by `-1` |

#### Humanoid

Humanoid includes one nominal task and **three customized tasks**, rather than a single modified task:

| Task ID | Environment change |
|---|---|
| `humanoid/normal` | Nominal physics |
| `humanoid/moon` | Gravity multiplied by `0.15` |
| `humanoid/carrystuff` | Torso and lower-waist mass and collider radius multiplied by `4.0` |
| `humanoid/tinyfeet` | Shin mass and collider radius multiplied by `0.5` |

Task IDs are spelling-sensitive. HalfCheetah uses `carry_stuff` and `tinyfoot`, while Humanoid uses `carrystuff` and `tinyfeet`.

### Define a custom Brax sequence

Add a sequence to `Brax/Nevo-CRL/continual_world_brax.py`:

```python
TASK_SEQS.update({
    "brax_hc_custom": [
        {
            "task": "halfcheetah/normal",
            "hint": "Run forward under nominal physics."
        },
        {
            "task": "halfcheetah/moon",
            "hint": "Run forward under low gravity."
        }
    ]
})
```

Then select it from the command line:

```bash
python train_our_ep.py --env_name=brax_hc_custom --population_size=5
```

Each sequence item must contain both `task` and `hint`. Keep one locomotion domain per sequence because HalfCheetah, Ant, and Humanoid use different observation and action dimensions.

New physical variants can be added to the corresponding `env_tasks` dictionary in:

- `Brax/Nevo-CRL/cbrax/halfcheetah.py`
- `Brax/Nevo-CRL/cbrax/ant.py`
- `Brax/Nevo-CRL/cbrax/humanoid.py`

## :beginner: Acknowledgements

This repository builds on [Continual World](https://github.com/awarelab/continual_world), [MetaWorld](https://github.com/Farama-Foundation/Metaworld), [Brax](https://github.com/google/brax), [JAXRL](https://github.com/ikostrikov/jaxrl), and [COTASP](https://github.com/Per-Pcs/CoTASP). We thank the authors and maintainers of these projects for making their work publicly available.

## ✉ Contact

For questions, please open an issue in this repository or email `lipengyi@tju.edu.cn`.
