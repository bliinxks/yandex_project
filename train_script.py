import argparse, json, os, time
import jax, torch
from types import SimpleNamespace
from mujoco_playground import registry, wrapper_torch
from mujoco_playground.config import manipulation_params
from rsl_rl.runners import OnPolicyRunner

p = argparse.ArgumentParser()
p.add_argument("--exp_name", required=True)
p.add_argument("--max_iters", type=int, default=1001)
p.add_argument("--num_envs", type=int, default=4096)
p.add_argument("--reward", nargs="*", default=[])
a = p.parse_args()

jax.config.update("jax_default_matmul_precision", "highest")
ENV_NAME = "PandaPickCube"
SEED = 1
device = "cuda:0"
log_dir = os.path.join("logs", a.exp_name)
os.makedirs(log_dir, exist_ok=True)

env_cfg = registry.get_default_config(ENV_NAME)
for item in a.reward:
    key, val = item.split("=")
    setattr(env_cfg.reward_config.scales, key, float(val))
    print("reward scale", key, "=", float(val), flush=True)
raw_env = registry.load(ENV_NAME, config=env_cfg)
brax_env = wrapper_torch.RSLRLBraxWrapper(raw_env, num_actors=a.num_envs, seed=SEED,
    episode_length=env_cfg.episode_length, action_repeat=1, device_rank=0)
brax_env.cfg = {}

cfg = manipulation_params.rsl_rl_config(ENV_NAME).to_dict()
cfg.pop("policy", {})
cfg["actor"] = {"class_name": "rsl_rl.models.mlp_model.MLPModel", "hidden_dims": [512, 256, 128], "activation": "elu",
    "distribution_cfg": {"class_name": "rsl_rl.modules.distribution.GaussianDistribution", "init_std": 1.0}}
cfg["critic"] = {"class_name": "rsl_rl.models.mlp_model.MLPModel", "hidden_dims": [512, 256, 128], "activation": "elu"}
if isinstance(raw_env.observation_size, dict):
    cfg["obs_groups"] = {"actor": ["state"], "critic": ["privileged_state"]}
else:
    cfg["obs_groups"] = {"actor": ["state"], "critic": ["state"]}
cfg["seed"] = SEED
cfg["max_iterations"] = a.max_iters
cfg["save_interval"] = 50
with open(os.path.join(log_dir, "config.json"), "w") as f:
    json.dump(cfg, f, indent=2, default=str)

runner = OnPolicyRunner(brax_env, cfg, log_dir, device=device)
t0 = time.time()
runner.learn(num_learning_iterations=a.max_iters, init_at_random_ep_len=False)
el = time.time() - t0
print(f"Обучение завершено за {el:.0f} с ({el / 60:.1f} мин)", flush=True)
