"""Mamba-2 (state space model) drop-in replacement for hepattn.models.Encoder."""

import torch
from torch import Tensor, nn

from hepattn.models.dense import Dense
from hepattn.models.encoder import Residual


def causal_conv1d_available() -> bool:
    try:
        from causal_conv1d.cpp_functions import causal_conv1d_fwd_function  # noqa: F401
    except ImportError:
        return False
    return True


class BiMamba2(nn.Module):
    """Bidirectional Mamba-2 mixer with circular (wrap-around) padding for periodic phi.

    bidir_mode:
        "full":  forward and backward Mamba2 both scan all `dim` channels; outputs are summed.
        "split": the forward Mamba2 scans channels [:dim/2] and the backward Mamba2 scans channels [dim/2:], each with
                 d_model = dim/2; outputs are concatenated (as BidirMambaBlock in jburzy/ssm_tracking). About a quarter of
                 the mixer parameters of "full" at the same expand.
    use_mem_eff_path: Mamba2's fused in_proj/conv/scan/out_proj kernel (mamba_split_conv1d_scan_combined).
    """

    LEN_MULTIPLE = 16
    BIDIR_MODES = ("full", "split")

    def __init__(
        self,
        dim: int,
        d_state: int = 64,
        d_conv: int = 4,
        expand: int = 2,
        headdim: int = 64,
        bidirectional: bool = True,
        wrap: int = 256,
        bidir_mode: str = "full",
        use_mem_eff_path: bool = False,
    ) -> None:
        super().__init__()
        from mamba_ssm import Mamba2  # lazy import so hepattn works without mamba_ssm

        if bidir_mode not in self.BIDIR_MODES:
            raise ValueError(f"bidir_mode must be one of {self.BIDIR_MODES}, got {bidir_mode!r}")
        self.split = bidirectional and bidir_mode == "split"
        if self.split and dim % 2:
            raise ValueError(f"bidir_mode='split' needs an even dim, got {dim}")
        d_model = dim // 2 if self.split else dim
        if (expand * d_model) % headdim:
            raise ValueError(f"expand * d_model = {expand * d_model} is not divisible by headdim {headdim} (bidir_mode={bidir_mode!r})")

        if use_mem_eff_path and not causal_conv1d_available():
            raise ImportError(
                "use_mem_eff_path=True needs the causal_conv1d package (mamba_ssm's fused path calls causal_conv1d_fwd_function); "
                "it is not installed in this environment. Use use_mem_eff_path=False."
            )

        kw = {"d_model": d_model, "d_state": d_state, "d_conv": d_conv, "expand": expand, "headdim": headdim, "use_mem_eff_path": use_mem_eff_path}
        self.fwd = Mamba2(**kw)
        self.bwd = Mamba2(**kw) if bidirectional else None
        self.wrap = wrap
        self.half = d_model

    def forward(self, x: Tensor, **kwargs) -> Tensor:
        seq_len = x.shape[1]
        if seq_len == 0:
            return x
        w = min(self.wrap, seq_len)
        # Circular padding: w hits before, w + extra after, so the scanned length is a multiple of LEN_MULTIPLE.
        # Triton specializes integer kernel args (seqlen) on divisibility by 16, but mamba_ssm's autotune cache is
        # keyed only on (chunk_size, hdim, dstate). With mixed lengths, a config tuned for one specialization is
        # reused for the other and can exceed shared memory (seen on RTX PRO 6000 Blackwell: 108032 > 101376 B).
        # A fixed divisibility gives one specialization, which the autotuner tunes (and prunes) itself.
        # The extra hits are real wrap-around context (never zeros) and are sliced off with the rest of the padding.
        extra = -(seq_len + 2 * w) % self.LEN_MULTIPLE
        if self.wrap == 0:
            # wrap=0: a non-periodic sort key (e.g. eta). No wrap-around context at all: the length padding is zeros at
            # the end, so the backward scan never sees hits from the other end of the sequence.
            x = nn.functional.pad(x, (0, 0, 0, extra))
        else:
            idx = torch.arange(-w, seq_len + w + extra, device=x.device) % seq_len
            x = x[:, idx]
        if self.split:
            out = torch.cat([self.fwd(x[..., : self.half].contiguous()), self.bwd(x[..., self.half :].flip(1).contiguous()).flip(1)], dim=-1)
        else:
            out = self.fwd(x)
            if self.bwd is not None:
                out = out + self.bwd(x.flip(1)).flip(1)
        return out[:, w : w + seq_len]


class MambaEncoderLayer(nn.Module):
    def __init__(
        self,
        dim: int,
        norm: str = "CustomLayerNorm",
        layer_scale: float | None = None,
        drop_path: float = 0.0,
        dense_kwargs: dict | None = None,
        mamba_kwargs: dict | None = None,
    ) -> None:
        super().__init__()
        self.mixer = Residual(BiMamba2(dim, **(mamba_kwargs or {})), dim=dim, norm=norm, layer_scale=layer_scale, drop_path=drop_path)
        self.dense = Residual(Dense(dim, **(dense_kwargs or {})), dim=dim, norm=norm, layer_scale=layer_scale, drop_path=drop_path)

    def forward(self, x: Tensor) -> Tensor:
        return self.dense(self.mixer(x))


class MambaEncoder(nn.Module):
    def __init__(
        self,
        num_layers: int,
        dim: int,
        norm: str = "CustomLayerNorm",
        layer_scale: float | None = None,
        drop_path: float = 0.0,
        dense_kwargs: dict | None = None,
        d_state: int = 64,
        d_conv: int = 4,
        expand: int = 2,
        headdim: int = 64,
        bidirectional: bool = True,
        wrap: int = 256,
        bidir_mode: str = "full",
        use_mem_eff_path: bool = False,
    ) -> None:
        """Same call signature as hepattn.models.Encoder, plus the BiMamba2 arguments (see BiMamba2 for bidir_mode).

        The Mamba arguments are explicit (not **kwargs) so that LightningCLI / jsonargparse accepts them in yaml configs.

        Notes:
            - Sorting uses a stable argsort on an fp32 copy of the sort key, so the hit order (and therefore the
              recurrent state) is deterministic. Ties that already exist in the key (e.g. fp16 phi) are broken by
              input index. Feed fp32 inputs to avoid creating ties in the first place.
            - Padded hits are zeroed, but with batch size > 1 they still pass through the scan and decay the state
              (Mamba2's dt has a bias). Training here uses batch size 1, where MaskFormer drops the mask.
        """
        super().__init__()
        mamba_kwargs = {"d_state": d_state, "d_conv": d_conv, "expand": expand, "headdim": headdim, "bidirectional": bidirectional, "wrap": wrap,
                        "bidir_mode": bidir_mode, "use_mem_eff_path": use_mem_eff_path}
        self.num_layers = num_layers
        self.dim = dim
        self.attn_type = "mamba"  # MaskFormer reads encoder.attn_type
        self.window_size = None
        self.layers = nn.ModuleList([
            MambaEncoderLayer(dim, norm, layer_scale, drop_path, dense_kwargs, mamba_kwargs) for _ in range(num_layers)
        ])

    def set_backend(self, attn_type: str) -> str:  # no-op, API compatibility
        return self.attn_type

    # Run Mamba's triton kernels eagerly so hepattn.callbacks.Compile does not trace them.
    @torch.compiler.disable
    def forward(self, x: Tensor, x_sort_value: Tensor | None = None, kv_mask: Tensor | None = None, **kwargs) -> Tensor:
        if x_sort_value is not None and x_sort_value.ndim == x.ndim:
            if x_sort_value.shape[-1] > 1:
                return self._forward_multi_order(x, x_sort_value, kv_mask)
            x_sort_value = x_sort_value[..., 0]
        x_sort_idx = None
        if x_sort_value is not None:
            x_sort_idx = torch.argsort(x_sort_value.float(), dim=-1, stable=True)
            x = torch.gather(x, dim=-2, index=x_sort_idx.unsqueeze(-1).expand_as(x))
            if kv_mask is not None:
                kv_mask = torch.gather(kv_mask, dim=-1, index=x_sort_idx)

        if kv_mask is not None:  # padded tokens would pollute the recurrent state
            x = x.masked_fill(~kv_mask.unsqueeze(-1), 0.0)

        for layer in self.layers:
            x = layer(x)

        if x_sort_idx is not None:
            x_unsort_idx = torch.argsort(x_sort_idx, dim=-1)
            x = torch.gather(x, -2, x_unsort_idx.unsqueeze(-1).expand_as(x))
        return x

    def _forward_multi_order(self, x: Tensor, x_sort_value: Tensor, kv_mask: Tensor | None = None) -> Tensor:
        """Multi-order encoder: layer i scans the hits sorted by x_sort_value[..., i % n_orders] (B, N, K), then unsorts.

        Same scheme as hepattn.models.Encoder._forward_multi_order. Use wrap=0 for non-periodic keys (eta-band SFC keys).
        """
        n_orders = x_sort_value.shape[-1]
        sort_idx = torch.argsort(x_sort_value.float(), dim=-2, stable=True)  # (batch, seq, n_orders)
        if kv_mask is not None:  # padded tokens would pollute the recurrent state
            x = x.masked_fill(~kv_mask.unsqueeze(-1), 0.0)
        for i, layer in enumerate(self.layers):
            idx = sort_idx[..., i % n_orders]
            xs = layer(torch.gather(x, -2, idx.unsqueeze(-1).expand_as(x)))
            x = torch.empty_like(xs).scatter_(-2, idx.unsqueeze(-1).expand_as(xs), xs)
            if kv_mask is not None:
                x = x.masked_fill(~kv_mask.unsqueeze(-1), 0.0)
        return x
