"""EPANET water-network environments.

* :mod:`wds.envs.env` -- ``WDSEnv``, the Gymnasium environment (build it with ``make_env(cfg)``)
* :mod:`wds.envs.vector_env` -- subprocess ``VectorEnv``
* :mod:`wds.envs.catalog` -- multi-discrete action catalog + EPANET decoder
* :mod:`wds.envs.mask` -- per-actuator rate-limit masking
* :mod:`wds.envs.epanet_control` -- the simulator core wrapped by ``WDSEnv``
  (mixins: :mod:`~wds.envs.epanet_toolkit` toolkit I/O, :mod:`~wds.envs.epanet_scenario`
  scenario and fire application, :mod:`~wds.envs.epanet_scoring` reward and metrics)
"""
