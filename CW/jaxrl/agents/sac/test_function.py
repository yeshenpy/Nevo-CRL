import jax
import jax.numpy as jnp

def _merge_one_tensor(w_a, w_b, m_a, m_b, m_common):
    """
    w_a / w_b:  同形状的权重张量 (A、B 两位父母)
    m_a / m_b:  shape=(out_dim,) 的 0–1 向量；表示整行/整通道来自哪位父母
    m_common:   shape=(out_dim,) 的 0–1 向量；共同继承、不改变
    返回:       混合后的权重张量
    """

    # 把 (out_dim,) 的行‑mask 广播成整个权重形状
    def _bcast(mask, w):  # 对任意维度 (Dense 2-D / Conv 4-D) 都适用
        reps = (1,) * (w.ndim - 1)  # 只在第 0 维复制
        return jnp.broadcast_to(mask.reshape(-1, *reps), w.shape)

    mask_a = _bcast(m_a, w_a)
    mask_b = _bcast(m_b, w_a)
    mask_c = _bcast(m_common, w_a)

    # 注意三类 mask 应互斥且相加 == 1；否则可再做归一化 / assert
    return w_a * (mask_a + mask_c) + w_b * mask_b

A = jnp.array([[1,2,3],[4,5,6],[7,8,9]])
B = jnp.array([[8,2,3],[4,8,6],[7,8,1]])
mask_A   = jnp.array([0,1,0])
mask_B   = jnp.array([1,0,0])
mask_com = jnp.array([0,0,1])

res = _merge_one_tensor(A, B, mask_A, mask_B, mask_com)
print(res)