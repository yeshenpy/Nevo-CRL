def single_actor_loss_fn(single_actor_params: Params, observations: jnp.ndarray, single_task_id: jnp.ndarray,
                         single_key: jnp.ndarray) -> Tuple[jnp.ndarray, InfoDict]:
    # print("TEST 1", observations.shape)
    # print("TEST 2", single_task_id.shape)
    dist, dicts = actor.apply_fn(
        {'params': single_actor_params}, observations, jnp.array([single_task_id]))
    actions = dist.sample(seed=single_key)
    log_probs = dist.log_prob(actions)
    q1, q2 = critic(observations, actions)
    q = jnp.minimum(q1, q2)
    actor_loss = (log_probs * temp() - q).mean()

    _info = {
        'hac_sac_loss': actor_loss,
        'entropy': -log_probs.mean(),
        'means': dicts['means'].mean()
    }

    for k in dicts['masks']:
        _info[k + '_rate_act'] = jnp.mean(dicts['masks'][k])

    for k in dicts['fau']:
        _info[k + '_fau'] = jnp.mean(dicts['fau'][k])

    return actor_loss, _info


single_actor_grad_fn = jax.value_and_grad(single_actor_loss_fn, has_aux=True)

batched_grad_fn = jax.vmap(
    single_actor_grad_fn,
    in_axes=(0, 0, 0, None, None),
    out_axes=(0, 0)
)