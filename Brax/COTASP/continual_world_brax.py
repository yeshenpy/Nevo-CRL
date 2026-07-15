import gym
import numpy as np
from typing import Tuple
from cbrax import make_brax_env

HORIZON = 1000  # 与你当前脚本一致的时间上限

TASK_SEQS = {
    "brax_hc_forgetting": [
        {
            "task": "halfcheetah/hugefoot",
            "hint": "Run with larger feet (foot×1.5). — Wider support polygon improves anti‑tip stability; enables longer stance but increases rotational inertia at the foot."
        },
        {
            "task": "halfcheetah/moon",
            "hint": "Low‑gravity running (gravity=0.15). — Longer flight phases and smaller ground reaction forces; requires lower joint angular velocities and re‑timed stance–swing phases."
        },
        {
            "task": "halfcheetah/carry_stuff",
            "hint": "Run while carrying extra mass on the torso (torso×4.0). — Center of mass shifts forward; requires stronger hip thrust, tighter pitch control, and smoother footstrike to prevent nosedive."
        },
        {
            "task": "halfcheetah/rainfall",
            "hint": "Run on a slippery surface (friction=0.4). — Tangential traction drops; encourages low‑impact landings, smaller force impulses, and higher cadence."
        },
        {
            "task": "halfcheetah/hugefoot",
            "hint": "Run with larger feet (foot×1.5). — Wider support polygon improves anti‑tip stability; enables longer stance but increases rotational inertia at the foot."
        },
        {
            "task": "halfcheetah/moon",
            "hint": "Low‑gravity running (gravity=0.15). — Longer flight phases and smaller ground reaction forces; requires lower joint angular velocities and re‑timed stance–swing phases."
        },
        {
            "task": "halfcheetah/carry_stuff",
            "hint": "Run while carrying extra mass on the torso (torso×4.0). — Center of mass shifts forward; requires stronger hip thrust, tighter pitch control, and smoother footstrike to prevent nosedive."
        },
        {
            "task": "halfcheetah/rainfall",
            "hint": "Run on a slippery surface (friction=0.4). — Tangential traction drops; encourages low‑impact landings, smaller force impulses, and higher cadence."
        },
    ],

    "brax_hc_transfer": [
        {
            "task": "halfcheetah/carry_stuff_hugegravity",
            "hint": "Carry load under high gravity (g×1.5 with torso×4.0). — Greatly increased normal forces and energy cost; needs higher thrust capacity, shorter swing, and robust anti‑pitch stabilization."
        },
        {
            "task": "halfcheetah/moon",
            "hint": "Low‑gravity running (gravity=0.15). — Longer flight phases and smaller ground reaction forces; requires lower joint angular velocities and re‑timed stance–swing phases."
        },
        {
            "task": "halfcheetah/defective_module",   # 论文名为 defective_sensor
            "hint": "Run with partially missing/corrupted observations (≈50% masked). — Tests robustness to sensor faults, redundancy of features, and implicit state inference."
        },
        {
            "task": "halfcheetah/hugefoot_rainfall",
            "hint": "Large feet on a slippery surface (foot×1.5, friction=0.4). — Stability improves but traction remains low; favors long stance and distributed, low‑impulse propulsion."
        },
        {
            "task": "halfcheetah/carry_stuff_hugegravity",
            "hint": "Carry load under high gravity (g×1.5 with torso×4.0). — Greatly increased normal forces and energy cost; needs higher thrust capacity, shorter swing, and robust anti‑pitch stabilization."
        },
        {
            "task": "halfcheetah/moon",
            "hint": "Low‑gravity running (gravity=0.15). — Longer flight phases and smaller ground reaction forces; requires lower joint angular velocities and re‑timed stance–swing phases."
        },
        {
            "task": "halfcheetah/defective_module",   # 论文名为 defective_sensor
            "hint": "Run with partially missing/corrupted observations (≈50% masked). — Tests robustness to sensor faults, redundancy of features, and implicit state inference."
        },
        {
            "task": "halfcheetah/hugefoot_rainfall",
            "hint": "Large feet on a slippery surface (foot×1.5, friction=0.4). — Stability improves but traction remains low; favors long stance and distributed, low‑impulse propulsion."
        },
    ],

    # 3) Robustness（normal → inverted_actions → normal → inverted_actions）
    "brax_hc_robustness": [
        {
            "task": "halfcheetah/normal",
            "hint": "Run forward efficiently under standard physics. — Baseline with full 18‑D observation; nominal gravity, friction, and foot size. Measures fundamental locomotion and energy efficiency."
        },
        {
            "task": "halfcheetah/inverted_actions",
            "hint": "Run with inverted actuator polarity / remapped actions. — Optimal commands approximately flip sign or reorder; stresses symmetry awareness and fast control remapping."
        },
        {
            "task": "halfcheetah/normal",
            "hint": "Run forward efficiently under standard physics. — Baseline with full 18‑D observation; nominal gravity, friction, and foot size. Measures fundamental locomotion and energy efficiency."
        },
        {
            "task": "halfcheetah/inverted_actions",
            "hint": "Run with inverted actuator polarity / remapped actions. — Optimal commands approximately flip sign or reorder; stresses symmetry awareness and fast control remapping."
        },
        {
            "task": "halfcheetah/normal",
            "hint": "Run forward efficiently under standard physics. — Baseline with full 18‑D observation; nominal gravity, friction, and foot size. Measures fundamental locomotion and energy efficiency."
        },
        {
            "task": "halfcheetah/inverted_actions",
            "hint": "Run with inverted actuator polarity / remapped actions. — Optimal commands approximately flip sign or reorder; stresses symmetry awareness and fast control remapping."
        },
        {
            "task": "halfcheetah/normal",
            "hint": "Run forward efficiently under standard physics. — Baseline with full 18‑D observation; nominal gravity, friction, and foot size. Measures fundamental locomotion and energy efficiency."
        },
        {
            "task": "halfcheetah/inverted_actions",
            "hint": "Run with inverted actuator polarity / remapped actions. — Optimal commands approximately flip sign or reorder; stresses symmetry awareness and fast control remapping."
        },
    ],

    # 4) Compositionality（tinyfeet → moon → carrystuff_hugegravity → tinyfeet_moon）
    "brax_hc_composition": [
        {
            "task": "halfcheetah/tinyfoot",
            "hint": "Run with smaller feet (foot×0.5). — Reduced contact area weakens anti‑tip margins; demands precise touchdown placement and conservative angular speeds."
        },
        {
            "task": "halfcheetah/moon",
            "hint": "Low‑gravity running (gravity=0.15). — Longer flight phases and smaller ground reaction forces; requires lower joint angular velocities and re‑timed stance–swing phases."
        },
        {
            "task": "halfcheetah/carry_stuff_hugegravity",
            "hint": "Carry load under high gravity (g×1.5 with torso×4.0). — Greatly increased normal forces and energy cost; needs higher thrust capacity, shorter swing, and robust anti‑pitch stabilization."
        },
        {
            "task": "halfcheetah/tinyfoot_moon",
            "hint": "Small feet in low gravity (foot×0.5, gravity=0.15). — Contact is fragile and airtime is long; needs careful anti‑tip control and gentle landing impulses."
        },
        {
            "task": "halfcheetah/tinyfoot",
            "hint": "Run with smaller feet (foot×0.5). — Reduced contact area weakens anti‑tip margins; demands precise touchdown placement and conservative angular speeds."
        },
        {
            "task": "halfcheetah/moon",
            "hint": "Low‑gravity running (gravity=0.15). — Longer flight phases and smaller ground reaction forces; requires lower joint angular velocities and re‑timed stance–swing phases."
        },
        {
            "task": "halfcheetah/carry_stuff_hugegravity",
            "hint": "Carry load under high gravity (g×1.5 with torso×4.0). — Greatly increased normal forces and energy cost; needs higher thrust capacity, shorter swing, and robust anti‑pitch stabilization."
        },
        {
            "task": "halfcheetah/tinyfoot_moon",
            "hint": "Small feet in low gravity (foot×0.5, gravity=0.15). — Contact is fragile and airtime is long; needs careful anti‑tip control and gentle landing impulses."
        },
    ],
}

TASK_SEQS.update({
    # 1) Forgetting（normal → hugefoot → rainfall → moon）×2
    "brax_ant_forgetting": [
        {"task": "ant/normal",
         "hint": "Walk under standard physics. — Baseline with full 27-D observation; nominal gravity, friction, and limb actuation."},
        {"task": "ant/hugefoot",
         "hint": "Walk with larger pods (body×1.5). — Wider support polygon improves anti-tip stability; enables longer stance but increases rotational inertia at the contact."},
        {"task": "ant/rainfall",
         "hint": "Walk on a slippery surface (friction=0.375). — Tangential traction drops; encourages low-impact landings, smaller force impulses, and higher cadence."},
        {"task": "ant/moon",
         "hint": "Low-gravity walking (gravity=0.7). — Longer flight phases and smaller ground reaction forces; requires re-timed stance–swing phases and softer touchdowns."},
        {"task": "ant/normal",
         "hint": "Walk under standard physics. — Baseline with full 27-D observation; nominal gravity, friction, and limb actuation."},
        {"task": "ant/hugefoot",
         "hint": "Walk with larger pods (body×1.5). — Wider support polygon improves anti-tip stability; enables longer stance but increases rotational inertia at the contact."},
        {"task": "ant/rainfall",
         "hint": "Walk on a slippery surface (friction=0.375). — Tangential traction drops; encourages low-impact landings, smaller force impulses, and higher cadence."},
        {"task": "ant/moon",
         "hint": "Low-gravity walking (gravity=0.7). — Longer flight phases and smaller ground reaction forces; requires re-timed stance–swing phases and softer touchdowns."},
    ],

    # 2) Transfer（四种失能）×2
    "brax_ant_transfer": [
        {"task": "ant/disabled_first_diagonal",
         "hint": "Disable front-left & rear-right legs. — Propulsion relies on the remaining pair; demands yaw suppression and roll compensation to avoid drift."},
        {"task": "ant/disabled_second_diagonal",
         "hint": "Disable front-right & rear-left legs. — Mirror allocation of support; tests symmetry awareness and precise duty-factor control."},
        {"task": "ant/disabled_forefeet",
         "hint": "Disable both forefeet. — Rear-driven propulsion shifts thrust backward; needs stronger hip extension and tighter pitch stabilization."},
        {"task": "ant/disabled_backfeet",
         "hint": "Disable both hindfeet. — Front-driven propulsion shifts thrust forward; requires anti-nosedive control and smoother footstrike timing."},
        {"task": "ant/disabled_first_diagonal",
         "hint": "Disable front-left & rear-right legs. — Propulsion relies on the remaining pair; demands yaw suppression and roll compensation to avoid drift."},
        {"task": "ant/disabled_second_diagonal",
         "hint": "Disable front-right & rear-left legs. — Mirror allocation of support; tests symmetry awareness and precise duty-factor control."},
        {"task": "ant/disabled_forefeet",
         "hint": "Disable both forefeet. — Rear-driven propulsion shifts thrust backward; needs stronger hip extension and tighter pitch stabilization."},
        {"task": "ant/disabled_backfeet",
         "hint": "Disable both hindfeet. — Front-driven propulsion shifts thrust forward; requires anti-nosedive control and smoother footstrike timing."},
    ],

    # 3) Robustness（normal ↔ inverted_actions）×4
    "brax_ant_robustness": [
        {"task": "ant/normal",
         "hint": "Walk under standard actuation. — Measures fundamental locomotion and energy efficiency."},
        {"task": "ant/inverted_actions",
         "hint": "Walk with inverted actuator polarity / remapped actions. — Optimal commands approximately flip sign or reorder; stresses symmetry awareness and fast control remapping."},
        {"task": "ant/normal",
         "hint": "Walk under standard actuation. — Measures fundamental locomotion and energy efficiency."},
        {"task": "ant/inverted_actions",
         "hint": "Walk with inverted actuator polarity / remapped actions. — Optimal commands approximately flip sign or reorder; stresses symmetry awareness and fast control remapping."},
        {"task": "ant/normal",
         "hint": "Walk under standard actuation. — Measures fundamental locomotion and energy efficiency."},
        {"task": "ant/inverted_actions",
         "hint": "Walk with inverted actuator polarity / remapped actions. — Optimal commands approximately flip sign or reorder; stresses symmetry awareness and fast control remapping."},
        {"task": "ant/normal",
         "hint": "Walk under standard actuation. — Measures fundamental locomotion and energy efficiency."},
        {"task": "ant/inverted_actions",
         "hint": "Walk with inverted actuator polarity / remapped actions. — Optimal commands approximately flip sign or reorder; stresses symmetry awareness and fast control remapping."},
    ],

    # 4) Compositionality（单扰动→单扰动→单扰动→组合）×2
    "brax_ant_composition": [
        {
            "task": "ant/disabled_hard1",  # nofeet_2_3_4
            "hint": "Walk with only leg-1 enabled (legs 2–4 off). — Single-leg support collapses the support polygon; demands high cadence, precise yaw suppression, and aggressive pitch control."
        },
        {
            "task": "ant/disabled_hard2",  # nofeet_1_3_4
            "hint": "Walk with only leg-2 enabled (legs 1–4 off except leg-2). — Mirror single-leg locomotion; requires accurate body-roll compensation and careful touchdown timing."
        },
        {
            "task": "ant/disabled_forefeet",  # nofeet_1_2
            "hint": "Walk with both forefeet disabled (nofeet_1_2). — Rear-driven propulsion shifts thrust backward; needs stronger hip extension and tighter pitch stabilization."
        },
        {
            "task": "ant/disabled_backfeet",  # nofeet_3_4
            "hint": "Walk with both hindfeet disabled (nofeet_3_4). — Front-driven propulsion shifts thrust forward; requires anti-nosedive control and smoother footstrike timing."
        },
        {
            "task": "ant/disabled_hard1",  # nofeet_2_3_4
            "hint": "Walk with only leg-1 enabled (legs 2–4 off). — Single-leg support collapses the support polygon; demands high cadence, precise yaw suppression, and aggressive pitch control."
        },
        {
            "task": "ant/disabled_hard2",  # nofeet_1_3_4
            "hint": "Walk with only leg-2 enabled (legs 1–4 off except leg-2). — Mirror single-leg locomotion; requires accurate body-roll compensation and careful touchdown timing."
        },
        {
            "task": "ant/disabled_forefeet",  # nofeet_1_2
            "hint": "Walk with both forefeet disabled (nofeet_1_2). — Rear-driven propulsion shifts thrust backward; needs stronger hip extension and tighter pitch stabilization."
        },
        {
            "task": "ant/disabled_backfeet",  # nofeet_3_4
            "hint": "Walk with both hindfeet disabled (nofeet_3_4). — Front-driven propulsion shifts thrust forward; requires anti-nosedive control and smoother footstrike timing."
        },
    ],

})
TASK_SEQS.update({
    "brax_hum": [
        {"task": "humanoid/normal",
         "hint": "Run forward efficiently under standard physics. — Baseline with full 376-D observation; nominal gravity and limb morphology. Measures fundamental locomotion and energy efficiency."},
        {"task": "humanoid/moon",
         "hint": "Low-gravity walking (gravity=0.15). — Longer flight phases and smaller ground reaction forces; requires lower joint angular velocities and re-timed stance–swing phases."},
        {"task": "humanoid/carrystuff",
         "hint": "Run while carrying extra mass on the torso and waist (torso×4.0, lwaist×4.0). — Center-of-mass inertia increases; needs stronger hip thrust, tighter pitch control, and smoother footstrike."},
        {"task": "humanoid/tinyfeet",
         "hint": "Run with shortened shins (shin×0.5). — Reduced lever arms weaken push-off power; demands faster cadence and precise touchdown placement."}]})



# TASK_SEQS.update({
#
#     # 1) Forgetting：hugefoot → moon → rainfall → disabled_first_diagonal → 2nd pass
#     "brax_ant_forgetting": [
#         {
#             "task": "ant/hugefoot",
#             "hint": "Walk with larger body pods (Body×1.5). — Wider contact pads enlarge the support polygon but raise inertia, favouring flatter gaits and broader stance."
#         },
#         {
#             "task": "ant/moon",
#             "hint": "Low-gravity trotting (gravity ≈ 0.7 g). — Smaller normal forces lengthen aerial phases; requires springier leg extension and softer landings."
#         },
#         {
#             "task": "ant/rainfall",
#             "hint": "Walk on a slippery plane (friction ≈ 0.38). — Lower traction rewards gentle footfall, higher cadence and reduced push-off impulses."
#         },
#         {
#             "task": "ant/disabled_first_diagonal",
#             "hint": "Front-left & rear-right legs disabled. — Must propel with remaining legs while counteracting yaw and roll asymmetries."
#         },
#         {
#             "task": "ant/hugefoot",
#             "hint": "Walk with larger body pods (Body×1.5). — Wider contact pads enlarge the support polygon but raise inertia, favouring flatter gaits and broader stance."
#         },
#         {
#             "task": "ant/moon",
#             "hint": "Low-gravity trotting (gravity ≈ 0.7 g). — Smaller normal forces lengthen aerial phases; requires springier leg extension and softer landings."
#         },
#         {
#             "task": "ant/rainfall",
#             "hint": "Walk on a slippery plane (friction ≈ 0.38). — Lower traction rewards gentle footfall, higher cadence and reduced push-off impulses."
#         },
#         {
#             "task": "ant/disabled_first_diagonal",
#             "hint": "Front-left & rear-right legs disabled. — Must propel with remaining legs while counteracting yaw and roll asymmetries."
#         },
#     ],
#
#     # 2) Transfer：disabled_hard1 → moon → inverted_actions → hugefoot → 2nd pass
#     "brax_ant_transfer": [
#         {
#             "task": "ant/disabled_hard1",
#             "hint": "Only front hips powered (6 actuators off). — Tests forward propulsion with minimal actuation and demands strong fore-limb coordination."
#         },
#         {
#             "task": "ant/moon",
#             "hint": "Low-gravity trotting (gravity ≈ 0.7 g). — Smaller normal forces lengthen aerial phases; requires springier leg extension and softer landings."
#         },
#         {
#             "task": "ant/inverted_actions",
#             "hint": "Actuator polarity inverted. — Optimal torques flip sign; stresses symmetry awareness and fast policy remapping."
#         },
#         {
#             "task": "ant/hugefoot",
#             "hint": "Walk with larger body pods (Body×1.5). — Wider contact pads enlarge the support polygon but raise inertia, favouring flatter gaits and broader stance."
#         },
#         {
#             "task": "ant/disabled_hard1",
#             "hint": "Only front hips powered (6 actuators off). — Tests forward propulsion with minimal actuation and demands strong fore-limb coordination."
#         },
#         {
#             "task": "ant/moon",
#             "hint": "Low-gravity trotting (gravity ≈ 0.7 g). — Smaller normal forces lengthen aerial phases; requires springier leg extension and softer landings."
#         },
#         {
#             "task": "ant/inverted_actions",
#             "hint": "Actuator polarity inverted. — Optimal torques flip sign; stresses symmetry awareness and fast policy remapping."
#         },
#         {
#             "task": "ant/hugefoot",
#             "hint": "Walk with larger body pods (Body×1.5). — Wider contact pads enlarge the support polygon but raise inertia, favouring flatter gaits and broader stance."
#         },
#     ],
#
#     # 3) Robustness：normal ↔ inverted_actions
#     "brax_ant_robustness": [
#         {
#             "task": "ant/normal",
#             "hint": "Walk efficiently under standard physics. — Baseline with full 27-D observation; nominal gravity, friction, and limb actuation."
#         },
#         {
#             "task": "ant/inverted_actions",
#             "hint": "Actuator polarity inverted. — Motor torques must flip sign; stresses symmetry awareness and fast control remapping."
#         },
#         {
#             "task": "ant/normal",
#             "hint": "Walk efficiently under standard physics. — Baseline with full 27-D observation; nominal gravity, friction, and limb actuation."
#         },
#         {
#             "task": "ant/inverted_actions",
#             "hint": "Actuator polarity inverted. — Motor torques must flip sign; stresses symmetry awareness and fast control remapping."
#         },
#         {
#             "task": "ant/normal",
#             "hint": "Walk efficiently under standard physics. — Baseline with full 27-D observation; nominal gravity, friction, and limb actuation."
#         },
#         {
#             "task": "ant/inverted_actions",
#             "hint": "Actuator polarity inverted. — Motor torques must flip sign; stresses symmetry awareness and fast control remapping."
#         },
#         {
#             "task": "ant/normal",
#             "hint": "Walk efficiently under standard physics. — Baseline with full 27-D observation; nominal gravity, friction, and limb actuation."
#         },
#         {
#             "task": "ant/inverted_actions",
#             "hint": "Actuator polarity inverted. — Motor torques must flip sign; stresses symmetry awareness and fast control remapping."
#         },
#     ],
# })
TASK_SEQS.update({
    "brax_hum_forgetting": [
        {
            "task": "humanoid/tinyfeet",
            "hint": "Run with shortened shins (shin×0.5). — Smaller lever arms reduce push-off power; needs faster cadence and precise foot placement."
        },
        {
            "task": "humanoid/moon",
            "hint": "Low-gravity walking (gravity = 0.15). — Lower weight lengthens flight phases; requires re-timed stance–swing and gentler landings."
        },
        {
            "task": "humanoid/carrystuff",
            "hint": "Run while carrying 4× torso+waist mass. — Raises COM inertia; demands stronger hip drive and tighter core stabilization."
        },
        {
            "task": "humanoid/normal",
            "hint": "Run efficiently under standard physics. — Baseline with full 376-D observation; nominal gravity and limb morphology."
        },
        {
            "task": "humanoid/tinyfeet",
            "hint": "Run with shortened shins (shin×0.5). — Smaller lever arms reduce push-off power; needs faster cadence and precise foot placement."
        },
        {
            "task": "humanoid/moon",
            "hint": "Low-gravity walking (gravity = 0.15). — Lower weight lengthens flight phases; requires re-timed stance–swing and gentler landings."
        },
        {
            "task": "humanoid/carrystuff",
            "hint": "Run while carrying 4× torso+waist mass. — Raises COM inertia; demands stronger hip drive and tighter core stabilization."
        },
        {
            "task": "humanoid/normal",
            "hint": "Run efficiently under standard physics. — Baseline with full 376-D observation; nominal gravity and limb morphology."
        },
    ],
    "brax_hum_transfer": [
        {
            "task": "humanoid/carrystuff",
            "hint": "Run while carrying 4× torso+waist mass. — Raises COM inertia; demands stronger hip drive and tighter core stabilization."
        },
        {
            "task": "humanoid/moon",
            "hint": "Low-gravity walking (gravity = 0.15). — Lower weight lengthens flight phases; requires re-timed stance–swing and gentler landings."
        },
        {
            "task": "humanoid/tinyfeet",
            "hint": "Run with shortened shins (shin×0.5). — Smaller lever arms reduce push-off power; needs faster cadence and precise foot placement."
        },
        {
            "task": "humanoid/normal",
            "hint": "Run efficiently under standard physics. — Baseline with full 376-D observation; nominal gravity and limb morphology."
        },
        {
            "task": "humanoid/carrystuff",
            "hint": "Run while carrying 4× torso+waist mass. — Raises COM inertia; demands stronger hip drive and tighter core stabilization."
        },
        {
            "task": "humanoid/moon",
            "hint": "Low-gravity walking (gravity = 0.15). — Lower weight lengthens flight phases; requires re-timed stance–swing and gentler landings."
        },
        {
            "task": "humanoid/tinyfeet",
            "hint": "Run with shortened shins (shin×0.5). — Smaller lever arms reduce push-off power; needs faster cadence and precise foot placement."
        },
        {
            "task": "humanoid/normal",
            "hint": "Run efficiently under standard physics. — Baseline with full 376-D observation; nominal gravity and limb morphology."
        },
    ],
})


class RescaleReward(gym.RewardWrapper):
    def __init__(self, env, reward_scale: float):
        super().__init__(env)
        self._scale = float(reward_scale)

    def reward(self, r):
        return r * self._scale

class EpisodeMonitor(gym.Wrapper):
    """最小实现：在 episode 结束时往 info 填充 info['episode'] 和 info['success']。"""
    def __init__(self, env):
        super().__init__(env)
        self._ep_ret = 0.0
        self._ep_len = 0

    def reset(self, **kwargs):
        self._ep_ret = 0.0
        self._ep_len = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, rew, done, info = self.env.step(action)
        self._ep_ret += float(rew)
        self._ep_len += 1
        if done:
            print("???", done)
            info = dict(info)  # 复制，避免下游修改共享
            info["episode"] = {"r": self._ep_ret, "l": self._ep_len}
            # HalfCheetah 无成功信号，这里给 0.0；若你想自定义成功判别，可在此替换
            info["success"] = 0.0
        return obs, rew, done, info

def _parse_brax_task(name: str) -> Tuple[str, str]:
    """
    支持下列写法：
      • "halfcheetah/hugefoot"   • "ant:disabled_hard1"
      • "humanoid"  (等价 humanoid/normal)
    返回 (domain, task) 均为小写。
    """
    s = name.strip().lower()
    if "/" in s:
        domain, task = s.split("/", 1)
    elif ":" in s:
        domain, task = s.split(":", 1)
    else:                   # 只有域名 → 默认 normal
        domain, task = s, "normal"

    if domain not in {"halfcheetah", "ant", "humanoid"}:
        raise ValueError(f"Unknown brax domain: {domain}")
    return domain, task


class NumpyGymWrapper(gym.Wrapper):
    """确保进出都是 numpy，从而锁定 NumPy 路径。"""
    def __init__(self, env):
        super().__init__(env)
        self._ep_ret = 0.0
        self._ep_len = 0
    
    def reset(self, **kwargs):
        self._ep_ret = 0.0
        self._ep_len = 0
        out = self.env.reset(**kwargs)
        if isinstance(out, tuple):  # 兼容 (obs, info)
            out = out[0]
        return np.asarray(out, dtype=np.float32)

    def step(self, action):
        o, r, d, info = self.env.step(np.asarray(action, dtype=np.float32))
#        
#        if d:
#            info = dict(info)  # 复制，避免下游修改共享
#            info["episode"] = {"r": self._ep_ret, "l": self._ep_len}
#            # HalfCheetah 无成功信号，这里给 0.0；若你想自定义成功判别，可在此替换
#            info["success"] = d
        self._ep_ret += float(r)
        self._ep_len += 1
        
        if d:
            print(d, self._ep_len, self._ep_ret)
            info = dict(info)  
            info["episode"] = {"return": self._ep_ret, "length": self._ep_len}
            info["success"] = self._ep_ret
        
        return (np.asarray(o, dtype=np.float32),
                float(r),
                bool(d),
                info)

def make_numpy_env(domain, task, seed):
    env = make_brax_env(
        domain=domain,
        env_task=task,
        seed=seed,
        batch_size=None,          # 非向量化，GymWrapper（非 jitted）
        auto_reset=False,
        max_episode_steps=HORIZON,
    )
    env = gym.wrappers.ClipAction(env)
    env = NumpyGymWrapper(env)
    try:
        env.action_space.seed(seed)
        env.observation_space.seed(seed)
    except Exception:
        pass
    return env

    
    
def get_single_env(
    name,
    seed,
    randomization="random_init_all",
    add_episode_monitor=True,
    normalize_reward=False
):
    # 仅处理 Brax；如需兼容原有 Gym/Meta-World，可在此加分支
    domain, env_task = _parse_brax_task(name)
    
    env = make_numpy_env(domain, env_task, seed)
    # 直接用你已验证可运行的构建方式
#    env = make_brax_env(
#        domain=domain,
#        env_task=env_task,
#        seed=seed,
#        batch_size=None,       # 单环境，GymWrapper
#        auto_reset=False,
#        max_episode_steps=META_WORLD_TIME_HORIZON,
#    )

    # 行为与你原 get_single_env 一致：ClipAction -> （可选）RescaleReward -> （可选）EpisodeMonitor
#    env = gym.wrappers.ClipAction(env)
#    if normalize_reward:
#        env = RescaleReward(env, reward_scale=1.0 / META_WORLD_TIME_HORIZON)
#    if add_episode_monitor:
#        env = EpisodeMonitor(env)

    # 与现有代码兼容：下游会取 env.observation_space / action_space，并假设可 sample
    # GymWrapper 已提供 gym.spaces.Box，这里再显式设定随机种子
#    try:
#        env.action_space.seed(seed)
#        env.observation_space.seed(seed)
#    except Exception:
#        pass

    return env
