from __future__ import annotations

import json
from typing import Any


DISPATCH_ATTN_PROCESSORS: dict[str, Any] = {}


def parse_torch_compile_kwargs(raw: str) -> dict[str, Any]:
    spec = str(raw or "").strip()
    if not spec:
        return {"backend": "inductor", "fullgraph": False, "mode": "reduce-overhead"}
    try:
        payload = json.loads(spec)
    except Exception as exc:
        raise ValueError(f"invalid torch.compile kwargs JSON: {raw!r}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"torch.compile kwargs must be a JSON object: {raw!r}")
    return dict(payload)


def install_diffusers_attention_backend(
    backend: str,
    *,
    force_fa3_available: bool = False,
    coerce_attn_bias_mask_to_bool: bool = False,
) -> None:
    backend = str(backend or "").strip()
    if force_fa3_available:
        import diffusers.utils.import_utils as diffusers_import_utils  # type: ignore

        diffusers_import_utils._flash_attn_3_available = True

    if coerce_attn_bias_mask_to_bool:
        from diffusers.models import attention_dispatch as ad  # type: ignore

        orig_normalize = ad._normalize_attn_mask

        def normalize_attn_mask(attn_mask: Any, batch_size: int, seq_len_k: int) -> Any:
            try:
                if getattr(attn_mask, "dtype", None) is not None and attn_mask.dtype.is_floating_point:
                    attn_mask = attn_mask >= 0
            except Exception:
                pass
            return orig_normalize(attn_mask, batch_size, seq_len_k)

        ad._normalize_attn_mask = normalize_attn_mask

    if backend:
        from diffusers.models.attention_dispatch import attention_backend  # type: ignore

        with attention_backend(backend):
            pass


def install_dispatch_attention_processors(backend: str) -> None:
    import torch
    from diffusers.models.attention_dispatch import AttentionBackendName, dispatch_attention_fn  # type: ignore
    from diffusers.utils import deprecate  # type: ignore

    backend_name = AttentionBackendName(str(backend))

    def dispatch_sdpa(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        scale: float | None = None,
    ) -> torch.Tensor:
        query = query.transpose(1, 2).contiguous()
        key = key.transpose(1, 2).contiguous()
        value = value.transpose(1, 2).contiguous()
        return dispatch_attention_fn(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
            scale=scale,
            backend=backend_name,
        )

    class DispatchAttnProcessor2_0:
        def __call__(
            self,
            attn: Any,
            hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor | None = None,
            attention_mask: torch.Tensor | None = None,
            temb: torch.Tensor | None = None,
            *args: Any,
            **kwargs: Any,
        ) -> torch.Tensor:
            if len(args) > 0 or kwargs.get("scale", None) is not None:
                deprecate("scale", "1.0.0", "The `scale` argument is deprecated and will be ignored.")

            residual = hidden_states
            if attn.spatial_norm is not None:
                hidden_states = attn.spatial_norm(hidden_states, temb)

            input_ndim = hidden_states.ndim
            if input_ndim == 4:
                batch_size, channel, height, width = hidden_states.shape
                hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)

            batch_size, sequence_length, _ = (
                hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
            )

            if attention_mask is not None:
                attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)
                attention_mask = attention_mask.view(batch_size, attn.heads, -1, attention_mask.shape[-1])

            if attn.group_norm is not None:
                hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

            query = attn.to_q(hidden_states)

            if encoder_hidden_states is None:
                encoder_hidden_states = hidden_states
            elif attn.norm_cross:
                encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)

            key = attn.to_k(encoder_hidden_states)
            value = attn.to_v(encoder_hidden_states)

            inner_dim = key.shape[-1]
            head_dim = inner_dim // attn.heads
            query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
            key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
            value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

            if attn.norm_q is not None:
                query = attn.norm_q(query)
            if attn.norm_k is not None:
                key = attn.norm_k(key)

            hidden_states = dispatch_sdpa(query, key, value, attention_mask, scale=None)
            hidden_states = hidden_states.reshape(batch_size, -1, attn.heads * head_dim).to(query.dtype)
            hidden_states = attn.to_out[0](hidden_states)
            hidden_states = attn.to_out[1](hidden_states)

            if input_ndim == 4:
                hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)

            if attn.residual_connection:
                hidden_states = hidden_states + residual

            hidden_states = hidden_states / attn.rescale_output_factor
            return hidden_states

    class DispatchAttnAddedKVProcessor2_0:
        def __call__(
            self,
            attn: Any,
            hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor | None = None,
            attention_mask: torch.Tensor | None = None,
            *args: Any,
            **kwargs: Any,
        ) -> torch.Tensor:
            if len(args) > 0 or kwargs.get("scale", None) is not None:
                deprecate("scale", "1.0.0", "The `scale` argument is deprecated and will be ignored.")

            residual = hidden_states
            hidden_states = hidden_states.view(hidden_states.shape[0], hidden_states.shape[1], -1).transpose(1, 2)
            batch_size, sequence_length, _ = hidden_states.shape
            attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size, out_dim=4)

            if encoder_hidden_states is None:
                encoder_hidden_states = hidden_states
            elif attn.norm_cross:
                encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)

            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

            query = attn.to_q(hidden_states)
            query = attn.head_to_batch_dim(query, out_dim=4)

            encoder_hidden_states_key_proj = attn.add_k_proj(encoder_hidden_states)
            encoder_hidden_states_value_proj = attn.add_v_proj(encoder_hidden_states)
            encoder_hidden_states_key_proj = attn.head_to_batch_dim(encoder_hidden_states_key_proj, out_dim=4)
            encoder_hidden_states_value_proj = attn.head_to_batch_dim(encoder_hidden_states_value_proj, out_dim=4)

            if not attn.only_cross_attention:
                key = attn.to_k(hidden_states)
                value = attn.to_v(hidden_states)
                key = attn.head_to_batch_dim(key, out_dim=4)
                value = attn.head_to_batch_dim(value, out_dim=4)
                key = torch.cat([encoder_hidden_states_key_proj, key], dim=2)
                value = torch.cat([encoder_hidden_states_value_proj, value], dim=2)
            else:
                key = encoder_hidden_states_key_proj
                value = encoder_hidden_states_value_proj

            hidden_states = dispatch_sdpa(query, key, value, attention_mask, scale=None)
            hidden_states = hidden_states.reshape(batch_size, -1, residual.shape[1])
            hidden_states = attn.to_out[0](hidden_states)
            hidden_states = attn.to_out[1](hidden_states)
            hidden_states = hidden_states.transpose(-1, -2).reshape(residual.shape)
            hidden_states = hidden_states + residual
            return hidden_states

    DISPATCH_ATTN_PROCESSORS.clear()
    DISPATCH_ATTN_PROCESSORS.update(
        {
            "AttnProcessor2_0": DispatchAttnProcessor2_0,
            "AttnAddedKVProcessor2_0": DispatchAttnAddedKVProcessor2_0,
        }
    )


def apply_dispatch_attention_processors(pipe: Any) -> dict[str, Any]:
    if not DISPATCH_ATTN_PROCESSORS:
        return {"seen": {}, "replaced": {}}

    replaced: dict[str, int] = {}
    seen: dict[str, int] = {}
    for component_name in ("unet", "brushnet"):
        component = getattr(pipe, component_name, None)
        if component is None or not hasattr(component, "named_modules"):
            continue
        for _name, module in component.named_modules():
            if not hasattr(module, "processor"):
                continue
            proc = module.processor
            key = f"{component_name}.{proc.__class__.__name__}"
            seen[key] = seen.get(key, 0) + 1
            replacement_cls = DISPATCH_ATTN_PROCESSORS.get(proc.__class__.__name__)
            if replacement_cls is None:
                continue
            if hasattr(module, "set_processor"):
                module.set_processor(replacement_cls())
            else:
                module.processor = replacement_cls()
            replaced[key] = replaced.get(key, 0) + 1
    return {"seen": seen, "replaced": replaced}


def install_lora_adapter_compat_patch() -> list[str]:
    patched: list[str] = []
    try:
        from libs.unet_motion_model import UNetMotionModel  # type: ignore

        if not hasattr(UNetMotionModel, "load_lora_adapter"):

            def load_lora_adapter(self: Any, state_dict: Any, **kwargs: Any) -> Any:
                kwargs.pop("prefix", None)
                kwargs.pop("metadata", None)
                kwargs.pop("hotswap", None)
                return self.load_attn_procs(state_dict, **kwargs)

            UNetMotionModel.load_lora_adapter = load_lora_adapter
            patched.append("libs.unet_motion_model.UNetMotionModel.load_lora_adapter")
    except Exception:
        pass
    return patched


def configure_torch_inductor() -> None:
    try:
        import torch._inductor.config as inductor_config

        inductor_config.shape_padding = False
        inductor_config.conv_1x1_as_mm = True
        inductor_config.coordinate_descent_tuning = False
        inductor_config.coordinate_descent_check_all_directions = False
        inductor_config.epilogue_fusion = False
    except Exception:
        pass


def apply_torch_compile(pipe: Any, modules: str, kwargs_json: str) -> dict[str, Any]:
    import torch

    wanted = [part.strip() for part in str(modules or "").split(",") if part.strip()]
    if not wanted:
        return {"compiled": [], "kwargs": {}}

    configure_torch_inductor()
    compile_kwargs = parse_torch_compile_kwargs(kwargs_json)
    compiled: list[str] = []
    for name in wanted:
        component = getattr(pipe, name, None)
        if component is None:
            raise RuntimeError(f"DiffuEraser pipeline has no component named {name!r} for torch.compile")
        if bool(getattr(component, "_wm_torch_compiled", False)):
            continue
        compiled_component = torch.compile(component, **compile_kwargs)
        setattr(compiled_component, "_wm_torch_compiled", True)
        setattr(pipe, name, compiled_component)
        compiled.append(name)
    return {"compiled": compiled, "kwargs": compile_kwargs}
