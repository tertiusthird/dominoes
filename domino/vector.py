from functools import partial
import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnvWrapper
from .env import DominoEnv
from .game import N_ACTIONS


class ObservationMaskVec(VecEnvWrapper):
    """Reutiliza a máscara recebida na observação, evitando uma segunda rodada de IPC."""
    def reset(self):
        self.last_obs = self.venv.reset()
        return self.last_obs

    def step_wait(self):
        result = self.venv.step_wait()
        self.last_obs = result[0]
        return result

    def env_method(self, method_name, *args, indices=None, **kwargs):
        if method_name == "action_masks":
            return [self.last_obs[i, -N_ACTIONS:].astype(bool) for i in self._get_indices(indices)]
        return self.venv.env_method(method_name, *args, indices=indices, **kwargs)


def make_env(**kwargs):
    # Evita que cada worker crie dezenas de threads para inferência de parceiros.
    import torch
    torch.set_num_threads(1)
    return DominoEnv(**kwargs)


def make_vector(n_envs, *, backend="subproc", seed=0, fixed_seats=False, scheduled_seeds=False, **kwargs):
    factories = [partial(make_env, learner_seat=i % 4 if fixed_seats else None,
                         **({"match_seed_start": seed + i, "match_seed_stride": n_envs}
                            if scheduled_seeds else {}), **kwargs)
                 for i in range(n_envs)]
    if backend == "dummy" or n_envs == 1:
        env = DummyVecEnv(factories)
    else:
        env = SubprocVecEnv(factories, start_method="forkserver")
    env = ObservationMaskVec(env)
    env.seed(seed)
    return env
