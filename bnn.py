"""Primitivas de rede binária: sinal com STE e camada linear binarizada."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SignSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        return torch.where(input >= 0, torch.tensor(1.0, device=input.device),
                           torch.tensor(-1.0, device=input.device))

    @staticmethod
    def backward(ctx, grad_output):
        input, = ctx.saved_tensors
        grad_input = grad_output.clone()
        grad_input[input.abs() > 1] = 0
        return grad_input


def binarize(x):
    return SignSTE.apply(x)


class BinarizedLinear(nn.Linear):
    def __init__(self, in_features, out_features, bias=False):
        super().__init__(in_features, out_features, bias)

    def forward(self, input):
        bin_weight = binarize(self.weight)
        return F.linear(input, bin_weight, self.bias)