import torch
import torch.nn as nn
import torch.nn.functional as F


def get_embedder(multires, input_dims):
    embed_kwargs = {
        "include_input": True,
        "input_dims": input_dims,
        "max_freq_log2": multires - 1,
        "num_freqs": multires,
        "log_sampling": True,
        "periodic_fns": [torch.sin, torch.cos],
    }
    embedder = Embedder(**embed_kwargs)
    return embedder.embed, embedder.out_dim


class Embedder:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self._create_embedding_fn()

    def _create_embedding_fn(self):
        embed_fns = []
        dims = self.kwargs["input_dims"]
        out_dim = 0
        if self.kwargs["include_input"]:
            embed_fns.append(lambda x: x)
            out_dim += dims

        max_freq = self.kwargs["max_freq_log2"]
        num_freqs = self.kwargs["num_freqs"]
        if self.kwargs["log_sampling"]:
            freq_bands = 2.0 ** torch.linspace(0.0, max_freq, steps=num_freqs)
        else:
            freq_bands = torch.linspace(2.0**0.0, 2.0**max_freq, steps=num_freqs)

        for freq in freq_bands:
            for periodic_fn in self.kwargs["periodic_fns"]:
                embed_fns.append(
                    lambda x, periodic_fn=periodic_fn, freq=freq: periodic_fn(x * freq)
                )
                out_dim += dims

        self.embed_fns = embed_fns
        self.out_dim = out_dim

    def embed(self, inputs):
        return torch.cat([fn(inputs) for fn in self.embed_fns], dim=-1)


class DeformNetwork2D(nn.Module):
    """Dimensional 2D counterpart of WRF-GS+'s DeformNetwork."""

    def __init__(self, depth=8, width=256, gaussian_multires=10):
        super().__init__()
        self.depth = depth
        self.width = width
        self.skips = [depth // 2]

        self.embed_tx_fn, tx_input_ch = get_embedder(6, 3)
        self.embed_xy_fn, xy_input_ch = get_embedder(gaussian_multires, 2)

        self.tx_out = 90
        self.posnet = nn.Sequential(
            nn.Linear(tx_input_ch, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, self.tx_out),
        )

        trunk_input_ch = xy_input_ch + self.tx_out
        self.linear = nn.ModuleList(
            [nn.Linear(trunk_input_ch, width)]
            + [
                nn.Linear(width, width)
                if i not in self.skips
                else nn.Linear(width + trunk_input_ch, width)
                for i in range(depth - 1)
            ]
        )

        self.gaussian_warp = nn.Linear(width, 2)
        self.gaussian_rotation = nn.Linear(width, 1)
        self.gaussian_scaling = nn.Linear(width, 2)
        self.gaussian_signal = nn.Linear(width, 3)
        self.gaussian_phase = nn.Linear(width, 3)

    def forward(self, xy, tx_position):
        tx_emb = self.posnet(self.embed_tx_fn(tx_position))
        xy_emb = self.embed_xy_fn(xy)
        trunk_input = torch.cat([xy_emb, tx_emb], dim=-1)

        h = trunk_input
        for index, layer in enumerate(self.linear):
            h = F.relu(layer(h))
            if index in self.skips:
                h = torch.cat([trunk_input, h], dim=-1)

        d_xy = self.gaussian_warp(h)
        d_rotation = self.gaussian_rotation(h)
        d_scaling = self.gaussian_scaling(h)
        signal_real = self.gaussian_signal(h)
        signal_phase = self.gaussian_phase(h)
        signal_complex = signal_real * torch.exp(1j * signal_phase)
        d_signal = torch.abs(signal_complex)
        return d_xy, d_rotation, d_scaling, d_signal
