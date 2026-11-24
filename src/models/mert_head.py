"""Model 2: frozen MERT-95M backbone (Li et al., 2024) + a linear head.

MERT is too slow to run every epoch, so we run it once per clip, average each of
its 13 hidden layers over time, and cache the result as (13, 768) per clip.
The head learns a softmax-weighted mix of the layers, then one linear layer.
"""
import numpy as np
import torch
from torch import nn
from tqdm import tqdm


class LayerWeightedHead(nn.Module):
    """Input: (batch, n_layers, dim) cached embeddings. Output: one logit per clip."""

    def __init__(self, n_layers=13, dim=768):
        super().__init__()
        self.layer_weights = nn.Parameter(torch.zeros(n_layers))  # starts as a plain average
        self.norm = nn.LayerNorm(dim)
        self.fc = nn.Linear(dim, 1)

    def forward(self, x):
        w = torch.softmax(self.layer_weights, dim=0)
        x = (x * w[None, :, None]).sum(dim=1)
        return self.fc(self.norm(x)).squeeze(1)


def load_mert(model_name, device):
    """Download (first time only) and load MERT and its feature extractor from Hugging Face."""
    from transformers import AutoModel, Wav2Vec2FeatureExtractor
    model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
    # MERT's remote code ignores the output_hidden_states kwarg on newer
    # transformers versions, so switch it on in the config instead.
    model.config.output_hidden_states = True
    model.config.return_dict = True
    model = model.to(device).eval()
    processor = Wav2Vec2FeatureExtractor.from_pretrained(model_name, trust_remote_code=True)
    return model, processor

@torch.no_grad()
def embed_clips(waveforms, model, processor, sample_rate, batch_size, device):
    """Run the frozen backbone over a list of 1-D waveforms.
    Returns float16 array of shape (n_clips, n_layers, hidden_dim).

    Newer transformers versions break MERT's output_hidden_states, so we
    collect the 13 hidden states ourselves with forward hooks:
    the encoder input (after its layer norm) plus each of the 12 layers."""
    captured = []

    def save(_module, _inp, output):
        captured.append(output[0] if isinstance(output, tuple) else output)

    hooks = [model.encoder.layer_norm.register_forward_hook(save)]
    hooks += [layer.register_forward_hook(save) for layer in model.encoder.layers]

    out = []
    try:
        for i in tqdm(range(0, len(waveforms), batch_size), desc="MERT"):
            batch = waveforms[i:i + batch_size]
            inputs = processor(batch, sampling_rate=sample_rate, return_tensors="pt", padding=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            captured.clear()
            model(**inputs)
            layers = torch.stack(captured, dim=1).mean(dim=2)   # (b, 13, dim)
            out.append(layers.cpu().numpy().astype(np.float16))
    finally:
        for h in hooks:
            h.remove()
    return np.concatenate(out)