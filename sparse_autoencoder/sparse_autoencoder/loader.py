import torch
from torch import nn

class EncoderOnly(nn.Module):
    """
    Lightweight encoder that computes pre-activation logits for SAE latents:
        logits = (x - pre_bias) @ W_enc^T + latent_bias
    """
    def __init__(self, W_enc: torch.Tensor, pre_bias: torch.Tensor, latent_bias: torch.Tensor):
        super().__init__()
        self.W_enc = nn.Parameter(W_enc, requires_grad=False)                # [M, D_in]
        self.pre_bias = nn.Parameter(pre_bias, requires_grad=False)          # [D_in]
        self.latent_bias = nn.Parameter(latent_bias, requires_grad=False)    # [M]

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.pre_bias) @ self.W_enc.t() + self.latent_bias

def _pick(tdict, *names):
    for n in names:
        if n in tdict:
            return tdict[n]
    return None

def load_sae(ckpt_path: str, device: torch.device):
    """
    Loads checkpoints saved by your train.py (FastAutoencoder). Expected layout:
      torch.save({'epoch': ...,'state_dict': ae.state_dict(),'cfg': {...}}, ckpt_path)
    Falls back to plain state_dict or full nn.Module if needed.
    Returns an object with .encode(x)->[B,M].
    """
    # Using default weights_only=False (PyTorch warning). For trusted ckpts this is fine.
    obj = torch.load(ckpt_path, map_location=device)

    # Case A: full Module saved directly
    if isinstance(obj, nn.Module):
        enc = getattr(obj, "encoder", obj)
        enc.to(device).eval()
        class Wrapper(nn.Module):
            @torch.no_grad()
            def encode(self, x):
                out = enc(x) if hasattr(enc, "__call__") else enc.encode(x)
                if isinstance(out, tuple): out = out[0]
                if isinstance(out, dict):
                    for k in ("acts","codes","h","z","logits"):
                        if k in out: out = out[k]; break
                return out
        return Wrapper()

    # Case B: dict payload with 'state_dict' (your train.py)
    if isinstance(obj, dict):
        sd = obj.get("state_dict", obj)
        if not isinstance(sd, dict):
            raise RuntimeError("Checkpoint dict missing 'state_dict'.")
        W_enc = _pick(sd, "encoder.weight", "ae.encoder.weight")
        pre_b = _pick(sd, "pre_bias", "ae.pre_bias", "encoder.pre_bias")
        lat_b = _pick(sd, "latent_bias", "ae.latent_bias", "encoder.latent_bias", "b_enc")

        if W_enc is None or pre_b is None or lat_b is None:
            keys = list(sd.keys())[:20]
            raise RuntimeError(f"Missing keys in state_dict. Need encoder.weight/pre_bias/latent_bias. Have keys sample: {keys}")

        W_enc = W_enc.to(device)
        pre_b = pre_b.to(device)
        lat_b = lat_b.to(device)

        print(f"[loader] encoder.weight: {tuple(W_enc.shape)}, pre_bias: {tuple(pre_b.shape)}, latent_bias: {tuple(lat_b.shape)}")
        model = EncoderOnly(W_enc=W_enc, pre_bias=pre_b, latent_bias=lat_b).to(device).eval()
        return model

    raise RuntimeError("Unrecognized checkpoint format for load_sae()")
