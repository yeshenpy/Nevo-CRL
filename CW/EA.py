import copy
import random

import numpy as np


def n_point_crossover(mask1, mask2, n_points, rng):
    """
    对过滤后的mask做n点交叉操作，保证交叉点在最重要的部分。

    参数：
      - mask1: 第一个父代的过滤后的mask
      - mask2: 第二个父代的过滤后的mask
      - n_points: 交叉点个数
      - rng: 随机数生成器（可选）

    返回：
      - crossover_mask: 交叉后的mask
    """
    length = len(mask1)

    # 随机选择n个交叉点
    crossover_points = rng.choice(range(1, length), size=min(n_points, length - 1), replace=False)

    # 创建交叉掩码，初始为全零（对应父代1的部分）
    crossover_mask = np.zeros(length, dtype=int)

    # 根据n点交叉决定哪些位置交换
    use_mask1 = True
    prev_cp = 0
    for cp in crossover_points:
        if use_mask1:
            crossover_mask[prev_cp:cp] = 1  # 使用父代2
        else:
            crossover_mask[prev_cp:cp] = 0  # 使用父代1
        use_mask1 = not use_mask1
        prev_cp = cp

    # 最后一段
    if use_mask1:
        crossover_mask[prev_cp:] = 1  # 使用父代2
    else:
        crossover_mask[prev_cp:] = 0  # 使用父代1

    return crossover_mask




def importance_based_crossover(top_ratio, parent1, parent2, parent1_mask_values, parent2_mask_values):
    child1, child2 = [], []


    child1_common_mask = []
    child2_common_mask = []

    uncommon_mask_child1_p1 = []
    uncommon_mask_child1_p2 = []

    uncommon_mask_child2_p1 = []
    uncommon_mask_child2_p2 = []

    swap_number_total = 0
    for p1_layer, p2_layer, m1_layer, m2_layer in zip(parent1, parent2, parent1_mask_values, parent2_mask_values):

        assert  not np.any( np.array(p1_layer) > 1)
        assert not np.any(np.array(p2_layer) > 1)

        idx_p1 = np.flatnonzero(p1_layer)
        idx_p2 = np.flatnonzero(p2_layer)
        common_idx = np.intersect1d(idx_p1, idx_p2, assume_unique=True)
        uni_idx_p1 = np.setdiff1d(idx_p1, common_idx, assume_unique=True)
        uni_idx_p2 = np.setdiff1d(idx_p2, common_idx, assume_unique=True)

        c1 = p1_layer.copy()
        c2 = p2_layer.copy()

        child_1_common_layer = np.ones_like(c1)
        child_2_common_layer = np.ones_like(c2)
        # ③ 计算各自独有部分的重要度，并选出 top‑k
        def top_k(idx_arr, imp_arr):
            if idx_arr.size == 0:
                return None
            k = max(1, int(np.ceil(idx_arr.size * top_ratio)))
            k = min(k, idx_arr.size)

            rel_top = np.argpartition(-imp_arr, k - 1)[:k]
            rel_sorted = rel_top[np.argsort(imp_arr[rel_top])[::-1]]
            abs_sorted = idx_arr[rel_sorted]
            return abs_sorted


        top_p1 = top_k(uni_idx_p1, m1_layer[uni_idx_p1])
        top_p2 = top_k(uni_idx_p2, m2_layer[uni_idx_p2])
        if top_p1 is None or top_p2 is None:
            child1.append(c1)
            child2.append(c2)
            swap_number_total += 0
            child1_common_mask.append(child_1_common_layer.copy())
            child2_common_mask.append(child_2_common_layer.copy())

            uncommon_mask_child1_p1.append(np.zeros_like(p1_layer))
            uncommon_mask_child1_p2.append(np.zeros_like(p1_layer))

            uncommon_mask_child2_p2.append(np.zeros_like(p1_layer))
            uncommon_mask_child2_p1.append(np.zeros_like(p1_layer))

            continue


        child_1_common_layer[top_p1] = 0
        child_1_common_layer[top_p2] = 0



        child_2_common_layer[top_p1] = 0
        child_2_common_layer[top_p2] = 0



        c1[top_p1] = 0
        c1[top_p2] = 0
        c2[top_p1] = 0
        c2[top_p2] = 0

        swap_n = min(len(top_p1), len(top_p2))

        tag_p1 = ['p1'] * len(top_p1)
        tag_p2 = ['p2'] * len(top_p2)

        for _ in range(swap_n):
            if random.random() < 0.5:
                tmp =  copy.deepcopy(top_p1[_])
                top_p1[_] = copy.deepcopy(top_p2[_])
                top_p2[_] = tmp

                tag_p1[_], tag_p2[_] = 'p2', 'p1'

        c1_from_p1 = np.zeros_like(p1_layer)
        c1_from_p2 = np.zeros_like(p2_layer)
        c1_from_p1_idx = [top_p1[idx] for idx, t in enumerate(tag_p1) if t == 'p1']
        c1_from_p2_idx = [top_p1[idx] for idx, t in enumerate(tag_p1) if t == 'p2']

        c1_from_p1[c1_from_p1_idx] = 1.0
        c1_from_p2[c1_from_p2_idx] = 1.0

        c2_from_p1 = np.zeros_like(p1_layer)
        c2_from_p2 = np.zeros_like(p2_layer)

        c2_from_p1_idx = [top_p2[idx] for idx, t in enumerate(tag_p2) if t == 'p1']
        c2_from_p2_idx = [top_p2[idx] for idx, t in enumerate(tag_p2) if t == 'p2']

        c2_from_p1[c2_from_p1_idx] = 1.0
        c2_from_p2[c2_from_p2_idx] = 1.0

        uncommon_mask_child1_p1.append(c1_from_p1)
        uncommon_mask_child1_p2.append(c1_from_p2)

        uncommon_mask_child2_p2.append(c2_from_p2)
        uncommon_mask_child2_p1.append(c2_from_p1)

        assert not np.any( np.array(c1_from_p1) + np.array(c1_from_p2) + np.array(child_1_common_layer) > 1)

        c1[top_p1] = 1
        c2[top_p2] = 1

        child1.append(c1)
        child2.append(c2)
        swap_number_total += swap_n

        child_1_common_layer[top_p2] = 1.0
        child_2_common_layer[top_p1] = 1.0

        # child_1_common_layer[top_p2] = 1.0
        # child_2_common_layer[top_p2] = 1.0

        child1_common_mask.append(child_1_common_layer.copy())
        child2_common_mask.append(child_2_common_layer.copy())


    return child1, child2, swap_number_total, [child1_common_mask, child2_common_mask], [[uncommon_mask_child1_p1, uncommon_mask_child1_p2], [uncommon_mask_child2_p2, uncommon_mask_child2_p1]]



def evolution(top_ratio, current_mask_pop, current_mask_values, fitness_list):
    """
    在当前种群中找出适应度最高的两个个体，对这两个个体进行变异操作。
    其余个体保持原样返回。

    参数：
      - current_mask_pop: 当前种群，每个个体由若干层的 mask 组成（列表嵌套结构）
      - current_mask_values: 与 current_mask_pop 对应的激活程度列表（结构一致）
      - fitness_list: 每个个体的适应度值（数值越大越好）
      - mutation_prob: 变异时从1变为0的概率
      - rng: 可选的随机数生成器
    """

    pop_size = len(current_mask_pop)
    # 按照适应度从大到小排序获取索引
    sorted_indices = sorted(range(pop_size), key=lambda i: fitness_list[i], reverse=True)

    elite1_idx, elite2_idx, elite3_idx = sorted_indices[0], sorted_indices[1], sorted_indices[2]

    parent_A = np.array(current_mask_pop[elite1_idx])
    parent_B = np.array(current_mask_pop[elite2_idx])

    parent_A_values = np.array(current_mask_values[elite1_idx])
    parent_B_values = np.array(current_mask_values[elite2_idx])



    parents_index = [[elite1_idx, elite2_idx], [elite2_idx, elite1_idx]]
    change_ind_index = list(set(list(range(pop_size))) - set([elite1_idx, elite3_idx, elite2_idx]))
    change_num = 2

    new_masks = []
    common_masks = []
    uncommon_masks = []

    for _ in range(1):
        child1, child2, swap_number_total, c_masks, uc_masks = importance_based_crossover(top_ratio, parent_A, parent_B, parent_A_values, parent_B_values)
        new_masks.append(child1)
        new_masks.append(child2)
        common_masks.append(c_masks)
        uncommon_masks.append(uc_masks)
        # print(_, "common_masks", np.array(c_masks).shape)
        # print(_, "uncommon_masks", np.array(uc_masks).shape)
    new_masks = new_masks[: change_num]
    common_masks = common_masks[: change_num]
    uncommon_masks = uncommon_masks[: change_num]
    # print("common_masks", np.array(common_masks).shape)
    # print("uncommon_masks", np.array(uncommon_masks).shape)
    return change_ind_index, new_masks, parents_index, swap_number_total, common_masks[0], uncommon_masks[0]

def mutate_mask_1_to_0(mask, mutation_prob=0.05, rng=None):
    """
    对mask中每个bit为1的位置，以mutation_prob的概率将其置为0；0保持不变。
    mask: 可以是 list[np.array] 或 list[list[int]]
    返回新的 mask
    """
    if rng is None:
        rng = np.random.default_rng()

    new_mask = []
    for layer_vector in mask:
        layer_vector = np.array(layer_vector, dtype=int)
        flips = (layer_vector == 1) & (rng.random(size=layer_vector.shape) < mutation_prob)
        layer_vector[flips] = 0  # 仅 1 -> 0
        new_mask.append(layer_vector)
    return new_mask


def mutate_mask_equal_flip(mask_values, child_mask,  threshold=0.005, rng=None):
    """
    对传入的个体（由多个层组成）执行变异：
      1. 对于每一层中 mask 为1的位置，若对应的 mask_values 小于 threshold，
         以 mutation_prob 的概率将该位置从1变为0，同时记录翻转数量。
      2. 在当前为0的位置中随机选择同样数量的位置，将其设置为1。

    参数：
      - mask_values: 结构与 child_mask 一致的数值列表，表示各位置的激活程度
      - child_mask: 当前个体的 mask（列表结构，每个元素为一层的列表或数组）
      - mutation_prob: 变异概率
      - threshold: 判断激活程度低的阈值，默认 0.005
      - rng: 可选的随机数生成器，若为 None 则自动创建
    """
    if rng is None:
        rng = np.random.default_rng()

    new_mask = []
    for layer_idx in range(len(child_mask)):
        # 将当前层转换为 numpy 数组进行运算
        child_layer = np.array(child_mask[layer_idx], dtype=int).copy()
        layer_values = np.array(mask_values[layer_idx])

        active_indices = np.where(child_layer == 1)[0]

        active_values = np.abs(layer_values[active_indices])
        # 计算最小的 5% 的数量（至少为1）
        num_to_deactivate = max(1, int(len(active_indices) * 0.05))
        # 找到对应的最小值索引（按绝对值排序）
        sorted_idx = np.argsort(active_values)
        indices_to_flip = active_indices[sorted_idx[:num_to_deactivate]]

        zeros_indices = np.where(child_layer == 0)[0]
        child_layer[indices_to_flip] = 0
        num_flips = num_to_deactivate
        if zeros_indices.size > 0 and num_flips > 0:
            num_to_flip = min(int(num_flips), len(zeros_indices))
            flip_indices = rng.choice(zeros_indices, size=num_to_flip, replace=False)
            child_layer[flip_indices] = 1

        new_mask.append(child_layer.tolist())

    return new_mask



def only_reduce(mask_values, child_mask,  threshold=0.005, rng=None):
    """
    对传入的个体（由多个层组成）执行变异：
      1. 对于每一层中 mask 为1的位置，若对应的 mask_values 小于 threshold，
         以 mutation_prob 的概率将该位置从1变为0，同时记录翻转数量。
      2. 在当前为0的位置中随机选择同样数量的位置，将其设置为1。

    参数：
      - mask_values: 结构与 child_mask 一致的数值列表，表示各位置的激活程度
      - child_mask: 当前个体的 mask（列表结构，每个元素为一层的列表或数组）
      - mutation_prob: 变异概率
      - threshold: 判断激活程度低的阈值，默认 0.005
      - rng: 可选的随机数生成器，若为 None 则自动创建
    """
    if rng is None:
        rng = np.random.default_rng()

    new_mask = []
    for layer_idx in range(len(child_mask)):
        # 将当前层转换为 numpy 数组进行运算
        child_layer = np.array(child_mask[layer_idx], dtype=int).copy()
        layer_values = np.array(mask_values[layer_idx])

        # ========== 第 1 步：检测并翻转 ==========
        # 对于激活位为1，且对应的 value 小于 threshold 的位置，以 mutation_prob 的概率翻转为0
        flips_1_to_0 = (child_layer == 1) & (layer_values < threshold)
        child_layer[flips_1_to_0] = 0

        new_mask.append(child_layer.tolist())

    return new_mask



def mutate_mask(mask, mutation_prob=0.05, rng=None):
    """
    对mask中每个bit以mutation_prob的概率翻转。
    mask: 可以是 list[np.array] 或者 list[list[int]] 之类
    返回新的 mask
    """
    if rng is None:
        rng = np.random.default_rng()

    new_mask = []
    for layer_vector in mask:
        # 转成 numpy array 方便操作
        layer_vector = np.array(layer_vector, dtype=int)
        # 生成随机值，判断哪些位置翻转
        flips = rng.random(size=layer_vector.shape) < mutation_prob
        layer_vector[flips] = 1 - layer_vector[flips]  # 0->1 或 1->0
        new_mask.append(layer_vector)
    return new_mask



def mutate_best_two(current_mask_pop, current_mask_values, fitness_list,threshold=0.005, rng=None):
    """
    在当前种群中找出适应度最高的两个个体，对这两个个体进行变异操作。
    其余个体保持原样返回。

    参数：
      - current_mask_pop: 当前种群，每个个体由若干层的 mask 组成（列表嵌套结构）
      - current_mask_values: 与 current_mask_pop 对应的激活程度列表（结构一致）
      - fitness_list: 每个个体的适应度值（数值越大越好）
      - mutation_prob: 变异时从1变为0的概率
      - threshold: 激活程度阈值，小于该值认为激活程度低
      - rng: 可选的随机数生成器
    """
    if rng is None:
        rng = np.random.default_rng()

    pop_size = len(current_mask_pop)
    # 按照适应度从大到小排序获取索引
    sorted_indices = sorted(range(pop_size), key=lambda i: fitness_list[i], reverse=True)
    elite1_idx, elite2_idx = sorted_indices[0], sorted_indices[1]


    new_pop = []
    parents_pop = []
    # 分别对最好的两个个体执行变异
    for idx in [elite1_idx, elite1_idx, elite2_idx]:
        mask_values = current_mask_values[idx]
        individual_mask = current_mask_pop[idx]
        mutated_mask = mutate_mask_equal_flip(mask_values, individual_mask,
                                              threshold=threshold,
                                              rng=rng)
        new_pop.append(mutated_mask)
        parents_pop.append(idx)

    use = 0
    current_parents_index = list(range(pop_size))
    for index in range(pop_size):
        if index in [elite1_idx, elite2_idx]:
            continue

        if use < len(new_pop):
            current_mask_pop[index] = new_pop[use]
            current_parents_index[index] = parents_pop[use]
            use +=1
        else:
            assert  1 == 2

    current_mask_pop[elite1_idx] = mutate_mask_equal_flip(current_mask_values[elite1_idx], current_mask_pop[elite1_idx], threshold=0.005, rng=None)
    current_mask_pop[elite2_idx] = mutate_mask_equal_flip(current_mask_values[elite2_idx], current_mask_pop[elite2_idx], threshold=0.005, rng=None)

    return current_mask_pop, current_parents_index

