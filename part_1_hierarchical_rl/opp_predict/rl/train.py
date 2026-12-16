"""Train the decision layer with MaskablePPO (sb3-contrib).

    python3 -m opp_predict.rl.train --out runs/oracle_v1 --steps 1500000
    python3 -m opp_predict.rl.train --out runs/oracle_v1 --steps 1500000 --resume   # continue
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings

warnings.filterwarnings("ignore")


def parse_stages(text):
    """'1:0,2:300000,3:700000' -> [(0, 1), (300000, 2), (700000, 3)] (from step, n_opponents)"""
    out = []
    for part in text.split(","):
        n, step = part.split(":")
        out.append((int(float(step)), int(n)))
    return sorted(out)


def stage_at(stages, step):
    n = stages[0][1]
    for s, k in stages:
        if step >= s:
            n = k
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=float, default=1.5e6)
    ap.add_argument("--envs", type=int, default=0, help="parallel envs (0 = number of CPUs)")
    ap.add_argument("--pred", default="oracle", choices=["oracle", "none"])
    ap.add_argument("--obs", default="camera", choices=["camera", "perfect"])
    ap.add_argument("--w-progress", type=float, default=None, help="reward per metre (default in RLConfig)")
    ap.add_argument("--w-rel", type=float, default=None, help="reward per metre gained on the opponents")
    ap.add_argument("--w-overtake", type=float, default=None, help="reward per overtake (minus per lost place)")
    ap.add_argument("--w-collision", type=float, default=None, help="collision penalty")
    ap.add_argument("--stages", default="1:0,2:300000,3:700000",
                    help="curriculum n_opponents:from_step, comma separated")
    ap.add_argument("--n-steps", type=int, default=0, help="rollout length per env (0: 4096 / envs)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-end", type=float, default=0.1, help="final LR as a fraction of --lr")
    ap.add_argument("--target-kl", type=float, default=0.02)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--save-every", type=float, default=50_000)
    ap.add_argument("--keep-every", type=float, default=250_000)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init", default=None, help="start from this model's weights (fine-tune)")
    ap.add_argument("--opp-speed", default=None, help="lo,hi m/s opponent speed class (default in RLConfig)")
    ap.add_argument("--action-delay", default=None, help="lo,hi s action delay (default in RLConfig)")
    ap.add_argument("--pass-commit", action="store_true", help="ego ACC ignores a car beside it")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import numpy as np
    import torch
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

    from .env import make_env
    from .policy import OppAttentionExtractor

    os.makedirs(a.out, exist_ok=True)
    n_envs = a.envs or os.cpu_count() or 2
    n_steps = a.n_steps or max(128, 4096 // n_envs)
    stages = parse_stages(a.stages)
    latest, vn_path = os.path.join(a.out, "latest.zip"), os.path.join(a.out, "vecnormalize.pkl")
    resume = a.resume and os.path.exists(latest)

    rw = {k: v for k, v in dict(w_progress=a.w_progress, w_rel_progress=a.w_rel,
                                 w_overtake=a.w_overtake, w_collision=a.w_collision).items() if v is not None}
    pair = lambda txt: tuple(float(x) for x in txt.split(","))  # noqa: E731
    if a.opp_speed:
        rw["opp_speed_range"] = pair(a.opp_speed)
    if a.action_delay:
        rw["action_delay"] = pair(a.action_delay)
    if a.pass_commit:
        rw["pass_commit"] = True
    fns = [make_env(rank=a.seed * 100 + r, pred=a.pred, obs=a.obs, n_opponents=stages[0][1], **rw)
           for r in range(n_envs)]
    venv = SubprocVecEnv(fns, start_method="spawn") if n_envs > 1 else __import__(
        "stable_baselines3.common.vec_env", fromlist=["DummyVecEnv"]).DummyVecEnv(fns)
    venv = VecMonitor(venv)
    if resume and os.path.exists(vn_path):
        venv = VecNormalize.load(vn_path, venv)
        venv.training = True
    else:
        venv = VecNormalize(venv, norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=0.99)

    def lr_schedule(progress_remaining):         # 1 -> 0 over the run
        return a.lr * (a.lr_end + (1 - a.lr_end) * progress_remaining)

    if resume:
        model = MaskablePPO.load(latest, env=venv, device="cpu",
                                 custom_objects=dict(learning_rate=lr_schedule, lr_schedule=lr_schedule))
        print(f"resumed from {latest} at step {model.num_timesteps}")
    else:
        model = MaskablePPO(
            "MlpPolicy", venv, device="cpu", seed=a.seed, verbose=1,
            n_steps=n_steps, batch_size=min(1024, n_steps * n_envs), n_epochs=10,
            gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=a.ent, vf_coef=0.5,
            max_grad_norm=0.5, learning_rate=lr_schedule, target_kl=a.target_kl,
            policy_kwargs=dict(features_extractor_class=OppAttentionExtractor,
                               net_arch=dict(pi=[256, 256], vf=[256, 256]), activation_fn=torch.nn.ReLU))
        if a.init:
            model.set_parameters(a.init, exact_match=True, device="cpu")
            print(f"initialised from {a.init}")
        from dataclasses import asdict

        from .env import RLConfig
        env_cfg = asdict(RLConfig(pred=a.pred, obs=a.obs, n_opponents=stages[0][1], **rw))
        json.dump(dict(args=vars(a), n_envs=n_envs, n_steps=n_steps,
                       params=sum(p.numel() for p in model.policy.parameters()),
                       env=env_cfg),
                  open(os.path.join(a.out, "config.json"), "w"), indent=2, default=str)
    model.set_logger(configure(a.out, ["stdout", "csv"]))
    print(f"policy parameters: {sum(p.numel() for p in model.policy.parameters()):,}, envs {n_envs}, "
          f"rollout {n_steps} x {n_envs}")

    class Hooks(BaseCallback):
        def __init__(self):
            super().__init__()
            self.stage = None
            self.eps = []
            self.next_save = (model.num_timesteps // a.save_every + 1) * a.save_every
            self.next_keep = (model.num_timesteps // a.keep_every + 1) * a.keep_every
            self.t0, self.s0 = time.time(), model.num_timesteps

        def _set_stage(self):
            n = stage_at(stages, self.num_timesteps)
            if n != self.stage:
                self.training_env.env_method("set_stage", n)
                self.training_env.reset()
                print(f"[curriculum] step {self.num_timesteps}: {n} opponent(s)")
                self.stage = n

        def _on_training_start(self):
            self._set_stage()

        def _on_rollout_start(self):
            self._set_stage()

        def _on_step(self):
            for info in self.locals["infos"]:
                if "episode_stats" in info:
                    self.eps.append(info["episode_stats"])
            if self.num_timesteps >= self.next_save:
                self.model.save(latest)
                self.training_env.save(vn_path)
                self.next_save += a.save_every
            if self.num_timesteps >= self.next_keep:
                self.model.save(os.path.join(a.out, f"model_{self.num_timesteps}.zip"))
                self.next_keep += a.keep_every
            return True

        def _on_rollout_end(self):
            if self.eps:
                e = self.eps
                self.logger.record("race/collision_rate", np.mean([x["collision"] for x in e]))
                self.logger.record("race/progress_m", np.mean([x["progress"] for x in e]))
                self.logger.record("race/mean_speed", np.mean([x["progress"] / max(x["time"], 1e-6) for x in e]))
                self.logger.record("race/final_rank", np.mean([x["rank"] for x in e]))
                self.logger.record("race/masked_choices", np.mean([x["masked"] / max(x["steps"], 1) for x in e]))
                self.logger.record("race/episodes", len(e))
                self.eps = []
            self.logger.record("race/n_opponents", self.stage)
            sps = (self.num_timesteps - self.s0) / max(time.time() - self.t0, 1e-6)
            self.logger.record("race/steps_per_s", sps)
            left = (a.steps - self.num_timesteps) / max(sps, 1e-6)
            print(f"[progress] {self.num_timesteps:,}/{int(a.steps):,} steps, {sps:.0f} steps/s, "
                  f"about {left / 3600:.1f} h left")

    # sb3 adds total_timesteps to the current count when resuming
    remaining = int(a.steps) - (model.num_timesteps if resume else 0)
    if remaining > 0:
        model.learn(total_timesteps=remaining, callback=Hooks(), reset_num_timesteps=not resume)
    model.save(os.path.join(a.out, "final.zip"))
    model.save(latest)
    venv.save(vn_path)
    venv.close()


if __name__ == "__main__":
    main()
