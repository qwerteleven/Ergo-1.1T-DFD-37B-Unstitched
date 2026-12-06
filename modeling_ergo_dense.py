import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.models.ergo.configuration_ergo import ErgoConfig
from transformers.models.ergo.modeling_ergo import ErgoForCausalLM, ErgoSharedExpert

class ErgoDenseConfig(ErgoConfig):
    model_type = "ergo_dense"

    def __init__(self, student_inter_dim: int = 24576, **kwargs):
        kwargs.pop("quantization_config", None)
        super().__init__(**kwargs)
        self.student_inter_dim = student_inter_dim

class RoutedDenseBlock(nn.Module):
    def __init__(self, hidden_size: int, student_inter_dim: int):
        super().__init__()
        self.up_proj = nn.Linear(hidden_size, student_inter_dim, bias=False)
        self.down_proj = nn.Linear(student_inter_dim, hidden_size, bias=False)
        self.out_norm = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.up_proj(x))) * self.out_norm

class ErgoDistilledMoE(nn.Module):
    def __init__(self, config: ErgoDenseConfig):
        super().__init__()
        self.routed_scaling_factor = getattr(config, "moe_routed_scaling_factor", 2.8284271247461903)
        self.routed_dense = RoutedDenseBlock(config.hidden_size, config.student_inter_dim)
        self.shared_experts = ErgoSharedExpert(config)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        routed_out = self.routed_dense(hidden_states) * self.routed_scaling_factor
        return routed_out + self.shared_experts(hidden_states)

class ErgoDenseForCausalLM(ErgoForCausalLM):
    config_class = ErgoDenseConfig

    def __init__(self, config: ErgoDenseConfig):
        super().__init__(config)
        for layer_idx in range(1, config.num_hidden_layers):
            self.model.layers[layer_idx].mlp = ErgoDistilledMoE(config)

        def cast_to_bf16_hook(module, args, kwargs):
                if args:
                    args = (args[0].to(torch.bfloat16),) + args[1:]
                if "hidden_states" in kwargs and kwargs["hidden_states"] is not None:
                    kwargs["hidden_states"] = kwargs["hidden_states"].to(torch.bfloat16)
                return args, kwargs

        for layer in self.model.layers:
            layer.self_attn.register_forward_pre_hook(cast_to_bf16_hook, with_kwargs=True)
            layer.mlp.register_forward_pre_hook(cast_to_bf16_hook, with_kwargs=True)

AutoConfig.register("ergo_dense", ErgoDenseConfig)
AutoModelForCausalLM.register(ErgoDenseConfig, ErgoDenseForCausalLM)