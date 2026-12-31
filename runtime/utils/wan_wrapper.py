import os
import inspect
import types
from typing import List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from safetensors.torch import load_file as safe_load_file
from safetensors.torch import save_file as safe_save_file
from torch.distributed.checkpoint.filesystem import FileSystemReader

from utils.native_weights import load_native_weights, expand_patch_embedding
from utils.scheduler import FlowMatchScheduler, SchedulerInterface
from wan.modules.causal_model import CausalWanModel
from wan.modules.linear_attention import _init_sigmoid_logit, _inverse_silu
from wan.modules.model import WanModel
from wan.modules.t5 import umt5_xxl
from wan.modules.tokenizers import HuggingfaceTokenizer
from wan.modules.vae import _video_vae

MODEL_FOLDER = os.environ["WAN_MODEL_FOLDER"]


def swith_model_name(state_dict):
    new_state_dict = {}
    for key, value in state_dict.items():
        if ".attn1." in key:
            key = key.replace(".attn1.", ".self_attn.")
        if ".attn2." in key:
            key = key.replace(".attn2.", ".cross_attn.")
        if ".attn2_cam." in key:
            key = key.replace(".attn2_cam.", ".cross_attn_cam.")
        if ".to_q." in key:
            key = key.replace(".to_q.", ".q.")
        if ".to_k." in key:
            key = key.replace(".to_k.", ".k.")
        if ".to_k_render." in key:
            key = key.replace(".to_k_render.", ".k_render.")
        if ".to_v." in key:
            key = key.replace(".to_v.", ".v.")
        if ".to_v_render." in key:
            key = key.replace(".to_v_render.", ".v_render.")
        if ".to_out.0." in key:
            key = key.replace(".to_out.0.", ".o.")
        if ".ffn.net.0.proj." in key:
            key = key.replace(".ffn.net.0.proj.", ".ffn.0.")
        if ".ffn.net.2.proj." in key:
            key = key.replace(".ffn.net.2.proj.", ".ffn.2.")
        if ".norm2." in key:
            key = key.replace(".norm2.", ".norm3.")
        if "scale_shift_table" in key:
            key = key.replace("scale_shift_table", "head.modulation")
        if ".scale_shift_table" in key:
            key = key.replace(".scale_shift_table", ".modulation")
        if "proj_out" in key:
            key = key.replace("proj_out", "head.head")
        if "condition_embedder.time_proj." in key:
            key = key.replace("condition_embedder.time_proj.", "time_projection.1.")
        if "condition_embedder.time_embedder.linear_1." in key:
            key = key.replace("condition_embedder.time_embedder.linear_1.", "time_embedding.0.")
        if "condition_embedder.time_embedder.linear_2." in key:
            key = key.replace("condition_embedder.time_embedder.linear_2.", "time_embedding.2.")
        if "condition_embedder.text_embedder.linear_1." in key:
            key = key.replace("condition_embedder.text_embedder.linear_1.", "text_embedding.0.")
        if "condition_embedder.text_embedder.linear_2." in key:
            key = key.replace("condition_embedder.text_embedder.linear_2.", "text_embedding.2.")
        new_state_dict[key] = value
    return new_state_dict


class WanTextEncoder(torch.nn.Module):
    def __init__(self, model_name="Wan2.1-T2V-14B") -> None:
        super().__init__()
        self.text_encoder = umt5_xxl(
            encoder_only=True,
            return_tokenizer=False,
            dtype=torch.float32,
            device=torch.device("meta"),
        ).eval().requires_grad_(False)
        self.text_encoder.to_empty(device="cpu")

        model_dir = os.path.join(MODEL_FOLDER, "Wan2.1-T2V-1.3B")
        text_path = os.path.join(model_dir, "models_t5_umt5-xxl-enc-bf16.pth")
        if not os.path.isfile(text_path):
            text_path = os.path.join(model_dir, "models_t5_umt5-xxl-enc-bf16.safetensors")
        if not dist.is_initialized() or dist.get_rank() == 0:
            self.text_encoder.load_state_dict(load_native_weights(text_path), strict=True)
        self.tokenizer = HuggingfaceTokenizer(
            name=os.path.join(model_dir, "google", "umt5-xxl"),
            seq_len=512,
            clean="whitespace",
        )

    @property
    def device(self):
        return torch.cuda.current_device()

    def forward(self, text_prompts: List[str]) -> dict:
        ids, mask = self.tokenizer(text_prompts, return_mask=True, add_special_tokens=True)
        ids = ids.to(self.device)
        mask = mask.to(self.device)
        seq_lens = mask.gt(0).sum(dim=1).long()
        context = self.text_encoder(ids, mask)
        for row, seq_len in zip(context, seq_lens):
            row[seq_len:] = 0.0
        return {"prompt_embeds": context}


class WanVAEWrapper(torch.nn.Module):
    def __init__(self, model_name="Wan2.1-T2V-14B"):
        super().__init__()
        mean = [
            -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
            0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
        ]
        std = [
            2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
            3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
        ]
        self.mean = torch.tensor(mean, dtype=torch.float32)
        self.std = torch.tensor(std, dtype=torch.float32)
        vae_path = os.path.join(MODEL_FOLDER, "Wan2.1-T2V-1.3B", "Wan2.1_VAE.pth")
        self.model = _video_vae(pretrained_path=vae_path, z_dim=16).eval().requires_grad_(False)

    def forward(self, x: torch.Tensor, method: str = "encode", **kwargs) -> torch.Tensor:
        if method == "encode":
            return self.encode_to_latent(x)
        if method == "decode":
            return self.decode_to_pixel(x, **kwargs)
        raise ValueError(f"Unknown method {method}")

    def encode_to_latent(self, pixel: torch.Tensor) -> torch.Tensor:
        device, dtype = pixel.device, pixel.dtype
        scale = [self.mean.to(device=device, dtype=dtype), 1.0 / self.std.to(device=device, dtype=dtype)]
        output = [self.model.encode(u.unsqueeze(0), scale).float().squeeze(0) for u in pixel]
        return torch.stack(output, dim=0).permute(0, 2, 1, 3, 4)

    def decode_to_pixel(self, latent: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        zs = latent.permute(0, 2, 1, 3, 4)
        device, dtype = latent.device, latent.dtype
        scale = [self.mean.to(device=device, dtype=dtype), 1.0 / self.std.to(device=device, dtype=dtype)]
        decode_function = self.model.cached_decode if use_cache else self.model.decode
        output = [decode_function(u.unsqueeze(0), scale).float().clamp_(-1, 1).squeeze(0) for u in zs]
        return torch.stack(output, dim=0).permute(0, 2, 1, 3, 4)


def load_state_dict_from_folder_safetensors(path):
    return load_native_weights(path)


def _should_strip_model_prefix_for_safetensors(path):
    path = os.path.abspath(path)
    if os.path.basename(path) != "model.safetensors":
        return False
    generator_dir = os.path.dirname(path)
    checkpoint_dir = os.path.dirname(generator_dir)
    if os.path.basename(generator_dir) != "generator":
        return False
    checkpoint_name = os.path.basename(checkpoint_dir)
    if not checkpoint_name.startswith("checkpoint_model_"):
        return False
    suffix = checkpoint_name[len("checkpoint_model_"):]
    return suffix.isdigit()


def load_weight_state_dict(path):
    if path.endswith(".safetensors"):
        checkpoint = safe_load_file(path)
        if _should_strip_model_prefix_for_safetensors(path):
            checkpoint = {
                key[len("model."):] if key.startswith("model.") else key: value
                for key, value in checkpoint.items()
            }
        return checkpoint

    return load_native_weights(path)


def _filter_state_dict_keys(state_dict, skip_substrings):
    if not skip_substrings:
        return state_dict
    return {
        key: value
        for key, value in state_dict.items()
        if not any(skip in key for skip in skip_substrings)
    }


def dcp_load_dict(
    path,
    strip_model_prefix=True,
    cache_safetensors=True,
    use_safetensors_cache=True,
):
    if path.endswith(".safetensors"):
        auto_state_dict = safe_load_file(path)
    else:
        safe_file_name = "model.safetensors" if strip_model_prefix else "model_with_prefix.safetensors"
        safe_file_path = os.path.join(path, safe_file_name)
        if use_safetensors_cache and os.path.exists(safe_file_path):
            auto_state_dict = safe_load_file(safe_file_path)
        else:
            legacy_safe_file_path = os.path.join(path, "model.safetensors")
            if (
                use_safetensors_cache
                and not strip_model_prefix
                and os.path.exists(legacy_safe_file_path)
            ):
                auto_state_dict = safe_load_file(legacy_safe_file_path)
            else:
                reader = FileSystemReader(path)
                metadata = reader.read_metadata()
                auto_state_dict = {}
                for key, entry in metadata.state_dict_metadata.items():
                    auto_state_dict[key] = torch.empty(
                        entry.size,
                        dtype=entry.properties.dtype,
                        device=torch.device("meta"),
                    )
                dcp.load(state_dict=auto_state_dict, storage_reader=reader, no_dist=True)
            state_dict = {}
            for key, value in auto_state_dict.items():
                if "._fsdp_wrapped_module." in key:
                    key = key.replace("._fsdp_wrapped_module.", ".")
                if strip_model_prefix and key.startswith("model."):
                    key = key[len("model."):]
                elif not strip_model_prefix and not key.startswith("model."):
                    key = f"model.{key}"
                state_dict[key] = value
            if cache_safetensors:
                try:
                    safe_save_file(state_dict, safe_file_path)
                except OSError as error:
                    print(f"Warning: failed to cache DCP checkpoint as {safe_file_path}: {error}")
            return state_dict

    state_dict = {}
    for key, value in auto_state_dict.items():
        if "._fsdp_wrapped_module." in key:
            key = key.replace("._fsdp_wrapped_module.", ".")
        if strip_model_prefix and key.startswith("model."):
            key = key[len("model."):]
        elif not strip_model_prefix and not key.startswith("model."):
            key = f"model.{key}"
        state_dict[key] = value
    return state_dict


class WanDiffusionWrapper(torch.nn.Module):
    @staticmethod
    def _validate_strict_overlay(model, state_dict, weight_path):
        model_state = model.state_dict()
        unexpected = sorted(set(state_dict) - set(model_state))
        shape_mismatches = sorted(
            key
            for key in state_dict.keys() & model_state.keys()
            if tuple(state_dict[key].shape) != tuple(model_state[key].shape)
        )
        if unexpected or shape_mismatches:
            details = []
            if unexpected:
                details.append(f"unexpected={unexpected[:20]}")
            if shape_mismatches:
                samples = [
                    (
                        key,
                        tuple(state_dict[key].shape),
                        tuple(model_state[key].shape),
                    )
                    for key in shape_mismatches[:20]
                ]
                details.append(f"shape_mismatches={samples}")
            raise RuntimeError(
                f"strict overlay validation failed for {weight_path}: "
                + "; ".join(details)
            )
        print(
            f"validated strict overlay {weight_path}: "
            f"{len(state_dict)} tensors match model names and shapes"
        )

    @staticmethod
    def _zero_init_missing_linear_projectors(model, missing_keys):
        missing = set(missing_keys)
        with torch.no_grad():
            for module_name, module in model.named_modules():
                projector = getattr(module, "projector", None)
                if not isinstance(projector, torch.nn.Linear):
                    continue

                prefix = f"{module_name}.projector" if module_name else "projector"
                weight_key = f"{prefix}.weight"
                bias_key = f"{prefix}.bias"
                if weight_key in missing:
                    torch.nn.init.zeros_(projector.weight)
                if projector.bias is not None and bias_key in missing:
                    torch.nn.init.zeros_(projector.bias)

    @staticmethod
    def _init_missing_linear_history_gates(model, missing_keys):
        missing = set(missing_keys)
        decay_init = getattr(model.config, "linear_history_decay_init", None)
        gate_init = getattr(model.config, "linear_history_gate_init", None)
        with torch.no_grad():
            for module_name, module in model.named_modules():
                init_fn = getattr(module, "init_linear_history_gates_", None)
                if init_fn is None:
                    continue

                prefix = f"{module_name}." if module_name else ""
                missing_decay = f"{prefix}linear_history_decay_logit" in missing
                missing_gate = f"{prefix}linear_history_gate_logit" in missing
                missing_beta = (
                    f"{prefix}b.weight" in missing
                    or f"{prefix}b.bias" in missing
                )
                if missing_decay or missing_gate:
                    init_fn(
                        decay_init=decay_init if missing_decay else None,
                        gate_init=gate_init if missing_gate else None,
                    )
                if missing_beta:
                    init_beta_fn = getattr(module, "init_beta_projection_", None)
                    if init_beta_fn is not None:
                        init_beta_fn()

    @staticmethod
    def _init_missing_linear_history_output_gates(model, missing_keys):
        """Keep legacy checkpoints deterministic when they predate output gates."""
        missing = set(missing_keys)
        gate_init = getattr(model.config, "linear_history_output_gate_init", 0.1)
        with torch.no_grad():
            for module_name, module in model.named_modules():
                gate = getattr(module, "linear_history_output_gate", None)
                if not isinstance(gate, torch.nn.Linear):
                    continue
                prefix = f"{module_name}.linear_history_output_gate" if module_name else "linear_history_output_gate"
                if f"{prefix}.weight" in missing:
                    torch.nn.init.zeros_(gate.weight)
                if f"{prefix}.bias" in missing:
                    if getattr(module, "linear_memory_impl", "deltanet") == "ttt":
                        bias_init = _inverse_silu(float(gate_init))
                    else:
                        bias_init = _init_sigmoid_logit(float(gate_init))
                    gate.bias.fill_(bias_init)

    def __init__(
        self,
        model_name="Wan2.1-T2V-1.3B",
        timestep_shift=5.0,
        is_causal=False,
        ckpt_path=None,
        weight_list=None,
        filter_list=None,
        in_dim=36,
        self_attn_impl=None,
        causal_memory_impl=None,
        linear_attn_eps=None,
        linear_history_ratio=None,
        linear_history_decay_init=None,
        linear_history_gate_init=None,
        linear_history_output_gate_init=None,
        linear_history_lag_chunks=None,
        linear_memory_impl=None,
        softmax_every_n=None,
        attention_variant=None,
        use_camera_conditioning=None,
        strict_load=False,
    ):
        super().__init__()
        rank = dist.get_rank()
        weight_list = weight_list or []
        filter_list = filter_list or []

        model_path = os.path.join(MODEL_FOLDER, model_name)
        config = CausalWanModel.load_config(model_path) if is_causal else WanModel.load_config(model_path)
        config = dict(config)
        config["in_dim"] = in_dim
        if self_attn_impl is not None:
            config["self_attn_impl"] = self_attn_impl
        if causal_memory_impl is not None:
            config["causal_memory_impl"] = causal_memory_impl
        if linear_attn_eps is not None:
            config["linear_attn_eps"] = linear_attn_eps
        if linear_history_ratio is not None:
            config["linear_history_ratio"] = linear_history_ratio
        if linear_history_decay_init is not None:
            config["linear_history_decay_init"] = linear_history_decay_init
        if linear_history_gate_init is not None:
            config["linear_history_gate_init"] = linear_history_gate_init
        if linear_history_output_gate_init is not None:
            config["linear_history_output_gate_init"] = linear_history_output_gate_init
        if linear_history_lag_chunks is not None:
            config["linear_history_lag_chunks"] = linear_history_lag_chunks
        if linear_memory_impl is not None:
            config["linear_memory_impl"] = linear_memory_impl
        if softmax_every_n is not None:
            config["softmax_every_n"] = softmax_every_n
        if attention_variant is not None:
            config["attention_variant"] = attention_variant
        if use_camera_conditioning is not None:
            config["use_camera_conditioning"] = bool(use_camera_conditioning)

        model_cls = CausalWanModel if is_causal else WanModel
        with torch.device("meta"):
            self.model = model_cls(**config)
        self.model.to_empty(device="cpu")

        if rank == 0:
            if ckpt_path is not None:
                state_dict = dcp_load_dict(ckpt_path)
            else:
                state_dict = {}
                for weight_config in weight_list:
                    weight_path = weight_config["path"]
                    if os.path.isdir(weight_path):
                        loaded = load_state_dict_from_folder_safetensors(weight_path)
                    else:
                        loaded = load_weight_state_dict(weight_path)
                    if weight_config.get("switch_name", False):
                        loaded = swith_model_name(loaded)
                    loaded = _filter_state_dict_keys(loaded, filter_list)
                    loaded = expand_patch_embedding(loaded, self.model.state_dict())
                    if weight_config.get("strict_overlay", False):
                        self._validate_strict_overlay(
                            self.model, loaded, weight_path
                        )
                    state_dict.update(loaded)
            state_dict = _filter_state_dict_keys(state_dict, filter_list)
            missing_keys, unexpected_keys = self.model.load_state_dict(state_dict, strict=False)
            self._zero_init_missing_linear_projectors(self.model, missing_keys)
            self._init_missing_linear_history_gates(self.model, missing_keys)
            self._init_missing_linear_history_output_gates(self.model, missing_keys)
            if strict_load and (missing_keys or unexpected_keys):
                raise RuntimeError(
                    "strict model load failed: "
                    f"missing_keys={missing_keys[:20]}, "
                    f"unexpected_keys={unexpected_keys[:20]}"
                )
            print(f"load_model {model_path} missing_keys={len(missing_keys)} unexpected_keys={len(unexpected_keys)}")

        dist.barrier()

        self.uniform_timestep = not is_causal
        self.scheduler = FlowMatchScheduler(shift=timestep_shift, sigma_min=0.0, extra_one_step=True)
        self.scheduler.set_timesteps(1000, training=True)
        self.seq_len = 1560 * 24
        self._model_accepts_cam_emb = "cam_emb" in inspect.signature(self.model.forward).parameters
        self.post_init()

    def enable_gradient_checkpointing(self) -> None:
        self.model._set_gradient_checkpointing(True)

    def _convert_flow_pred_to_x0(self, flow_pred: torch.Tensor, xt: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        original_dtype = flow_pred.dtype
        flow_pred, xt, sigmas, timesteps = map(
            lambda x: x.double().to(flow_pred.device),
            [flow_pred, xt, self.scheduler.sigmas, self.scheduler.timesteps],
        )
        timestep_id = torch.argmin((timesteps.unsqueeze(0) - timestep.unsqueeze(1)).abs(), dim=1)
        sigma_t = sigmas[timestep_id].reshape(-1, 1, 1, 1)
        return (xt - sigma_t * flow_pred).to(original_dtype)

    @staticmethod
    def _convert_x0_to_flow_pred(scheduler, x0_pred: torch.Tensor, xt: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        original_dtype = x0_pred.dtype
        x0_pred, xt, sigmas, timesteps = map(
            lambda x: x.double().to(x0_pred.device),
            [x0_pred, xt, scheduler.sigmas, scheduler.timesteps],
        )
        timestep_id = torch.argmin((timesteps.unsqueeze(0) - timestep.unsqueeze(1)).abs(), dim=1)
        sigma_t = sigmas[timestep_id].reshape(-1, 1, 1, 1)
        return ((xt - x0_pred) / sigma_t).to(original_dtype)

    def _seq_len_for_forward(
        self,
        x: torch.Tensor,
        image_latent: Optional[torch.Tensor] = None,
        render_latent: Optional[torch.Tensor] = None,
    ) -> int:
        _, _, frames, height, width = x.shape
        if image_latent is not None:
            frames += image_latent.shape[2]
        if render_latent is not None:
            frames += render_latent.shape[2]

        patch_t, patch_h, patch_w = self.model.patch_size
        seq_len = (frames // patch_t) * (height // patch_h) * (width // patch_w)
        return max(self.seq_len, seq_len)

    def forward(
        self,
        noisy_image_or_video: torch.Tensor,
        conditional_dict: dict,
        timestep: torch.Tensor,
        exact_kv_cache: Optional[List[dict]] = None,
        linear_kv_cache: Optional[List[dict]] = None,
        crossattn_cache: Optional[List[dict]] = None,
        kv_size: Optional[Tuple[int, int]] = (0, 0),
        image_latent_input: Optional[torch.Tensor] = None,
        render_latent_input: Optional[torch.Tensor] = None,
        cam_emb: Optional[torch.Tensor] = None,
        freqs_offset: int = 0,
        linear_freqs_offset: Optional[int] = None,
        reference_latent_input: Optional[torch.Tensor] = None,
        ar_cache_mode: bool = False,
        ar_cache_tokens: int = 0,
        ar_cache_phase: Optional[str] = None,
        ar_cache_write: bool = True,
        camera_freqs_offset: Optional[int] = None,
    ) -> torch.Tensor:
        prompt_embeds = conditional_dict["prompt_embeds"]
        input_timestep = timestep[:, 0] if self.uniform_timestep else timestep
        image_latent = image_latent_input.permute(0, 2, 1, 3, 4) if image_latent_input is not None else None
        render_latent = render_latent_input.permute(0, 2, 1, 3, 4) if render_latent_input is not None else None
        reference_latent = reference_latent_input.permute(0, 2, 1, 3, 4) if reference_latent_input is not None else None
        model_input = noisy_image_or_video.permute(0, 2, 1, 3, 4)
        seq_len = self._seq_len_for_forward(model_input, image_latent, render_latent)
        model_kwargs = {}
        if self._model_accepts_cam_emb:
            model_kwargs["cam_emb"] = cam_emb

        if exact_kv_cache is not None or linear_kv_cache is not None:
            flow_pred = self.model(
                model_input,
                t=input_timestep,
                context=prompt_embeds,
                seq_len=seq_len,
                exact_kv_cache=exact_kv_cache,
                linear_kv_cache=linear_kv_cache,
                crossattn_cache=crossattn_cache,
                kv_size=kv_size,
                image_latent_input=image_latent,
                render_latent_input=render_latent,
                freqs_offset=freqs_offset,
                linear_freqs_offset=linear_freqs_offset,
                reference_latent_input=reference_latent,
                ar_cache_mode=ar_cache_mode,
                ar_cache_tokens=ar_cache_tokens,
                ar_cache_phase=ar_cache_phase,
                ar_cache_write=ar_cache_write,
                camera_freqs_offset=camera_freqs_offset,
                **model_kwargs,
            ).permute(0, 2, 1, 3, 4)
            if kv_size[1] < 0 and not ar_cache_mode:
                return flow_pred
        else:
            flow_pred = self.model(
                model_input,
                t=input_timestep,
                context=prompt_embeds,
                seq_len=seq_len,
                image_latent_input=image_latent,
                render_latent_input=render_latent,
                freqs_offset=freqs_offset,
                linear_freqs_offset=linear_freqs_offset,
                **model_kwargs,
            ).permute(0, 2, 1, 3, 4)

        pred_x0 = self._convert_flow_pred_to_x0(
            flow_pred=flow_pred.flatten(0, 1),
            xt=noisy_image_or_video.flatten(0, 1),
            timestep=timestep.flatten(0, 1),
        ).unflatten(0, flow_pred.shape[:2])
        return flow_pred, pred_x0

    def get_scheduler(self) -> SchedulerInterface:
        scheduler = self.scheduler
        scheduler.convert_x0_to_noise = types.MethodType(SchedulerInterface.convert_x0_to_noise, scheduler)
        scheduler.convert_noise_to_x0 = types.MethodType(SchedulerInterface.convert_noise_to_x0, scheduler)
        scheduler.convert_velocity_to_x0 = types.MethodType(SchedulerInterface.convert_velocity_to_x0, scheduler)
        self.scheduler = scheduler
        return scheduler

    def post_init(self):
        self.get_scheduler()
