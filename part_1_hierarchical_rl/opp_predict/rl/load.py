import io, zipfile
import numpy as np
import torch
from gymnasium import spaces
from . import features as F
from .policy import OppAttentionExtractor

POLICY_KWARGS = dict(features_extractor_class=OppAttentionExtractor,
                     net_arch=dict(pi=[256, 256], vf=[256, 256]), activation_fn=torch.nn.ReLU)

def load_policy(path):
    from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
    if not path.endswith(".zip"):
        path += ".zip"
    with zipfile.ZipFile(path) as z:
        state = torch.load(io.BytesIO(z.read("policy.pth")), map_location="cpu", weights_only=True)
    policy = MaskableActorCriticPolicy(spaces.Box(-5.0, 5.0, (F.OBS_DIM,), np.float32),
                                       spaces.Discrete(F.N_ACTIONS), lambda _: 0.0, **POLICY_KWARGS)
    policy.load_state_dict(state)
    policy.set_training_mode(False)
    return policy
