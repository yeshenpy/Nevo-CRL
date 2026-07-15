def actor_loss_fn(actor_params: Params) -> Tuple[jnp.ndarray, InfoDict]:
    dist, dicts = actor.apply_fn(
        {'params': actor_params}, batch.observations, jnp.array([task_id])
    )
    actions = dist.sample(seed=key)
    log_probs = dist.log_prob(actions)
    q1, q2 = critic(batch.observations, actions)
    q = jnp.minimum(q1, q2)
    actor_loss = (log_probs * temp() - q).mean()

    _info = {
        'hac_sac_loss': actor_loss,
        'entropy': -log_probs.mean(),
        'means': dicts['means'].mean(),
    }
    for k in dicts['masks']:
        _info[k + '_rate_act'] = jnp.mean(dicts['masks'][k])

    for k in dicts['fau']:
        _info[k + '_fau'] = jnp.mean(dicts['fau'][k])

    return actor_loss, _info
