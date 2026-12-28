"""Signed relevance for predicted logits, reduced to one value per neuron."""
from contextlib import contextmanager

import torch


def _targets(logits):
    if logits.ndim == 1:
        logits = logits[:, None]
    if logits.ndim != 2 or logits.shape[1] == 0 or not torch.isfinite(logits).all():
        raise ValueError("Expected finite classifier logits with shape [batch, classes].")
    if logits.shape[1] == 1:
        # A binary logit z is equivalent to class scores -z and z.
        pred = (logits[:, 0] >= 0).long()
        return pred, logits.abs()
    pred = logits.argmax(1)
    seed = torch.zeros_like(logits)
    seed.scatter_(1, pred[:, None], logits.gather(1, pred[:, None]))
    return pred, seed


def linear_lrp(activations, head, epsilon=0.0):
    """LRP-z (or epsilon) from a linear classifier to its input neurons.

    The predicted logit initializes relevance. The bias has no concept entry.
    A zero selected logit receives zero relevance.
    """
    if (not isinstance(head, torch.nn.Linear) or activations.ndim != 2
            or head.in_features != activations.shape[1] or epsilon < 0):
        raise ValueError("Expected [batch, neurons], a matching Linear head and epsilon >= 0.")
    with torch.no_grad():
        logits = head(activations)
        pred, seed = _targets(logits)
        denominator = logits + torch.where(logits < 0, -epsilon, epsilon)
        ratio = seed / torch.where(denominator == 0, torch.ones_like(logits), denominator)
        relevance = activations * (ratio @ head.weight)
    return pred, relevance


def _reduce(values, relevance):
    if values.ndim == 2:
        return values
    if values.ndim == 4:  # [batch, channels, height, width]
        axes = (2, 3)
    elif values.ndim == 3:  # [batch, tokens, features]
        axes = (1,)
    else:
        raise ValueError("Expected a dense, token or convolutional layer output.")
    return values.sum(dim=axes) if relevance else values.mean(dim=axes)


@contextmanager
def _record_layer(model, layer):
    states = [(module, module.training) for module in model.modules()]
    model.eval()
    outputs = []
    hook = layer.register_forward_hook(lambda m, args, result: outputs.append(result))
    try:
        yield outputs
    finally:
        hook.remove()
        for module, training in states:
            module.training = training


def _composite(model):
    try:
        from zennit.composites import EpsilonPlus, EpsilonPlusFlat
        from zennit.canonizers import SequentialMergeBatchNorm
        from zennit.torchvision import ResNetCanonizer
        from torchvision.models.resnet import ResNet
    except ImportError as exc:
        raise ImportError("Network LRP requires the full requirements.txt environment.") from exc
    canonizer = (ResNetCanonizer() if any(isinstance(m, ResNet) for m in model.modules())
                 else SequentialMergeBatchNorm())
    rule = EpsilonPlusFlat if any(isinstance(m, torch.nn.Conv2d) for m in model.modules()) else EpsilonPlus
    return rule(canonizers=[canonizer])


def layer_signals(model, layer, inputs, *, mode="relevance", composite=None):
    """Return predicted class IDs and a signed [batch, units] signal tensor.

    Supply a compatible Zennit composite for architectures requiring special
    propagation rules. An activation-only call does not import Zennit.
    """
    from contextlib import nullcontext

    if mode not in ("activation", "relevance"):
        raise ValueError("Choose activation or relevance.")
    relevance = mode == "relevance"
    if relevance and torch.is_inference_mode_enabled():
        raise ValueError("Network LRP requires autograd outside inference_mode.")
    if relevance and composite is None:
        composite = _composite(model)
    context = composite.context(model) if relevance else nullcontext()
    with torch.set_grad_enabled(relevance), context, _record_layer(model, layer) as outputs:
        x = inputs.detach().clone().requires_grad_(relevance)
        logits = model(x)
        pred, seed = _targets(logits.detach())
        if len(outputs) != 1 or not isinstance(outputs[0], torch.Tensor):
            raise ValueError("The target layer must produce one tensor exactly once per forward pass.")
        values = outputs[0]
        if relevance:
            values, = torch.autograd.grad(logits, values, grad_outputs=seed.reshape_as(logits))
        result = _reduce(values.detach(), relevance)
        if result.shape[0] != len(pred) or not torch.isfinite(result).all():
            raise ValueError("Invalid neuron signals.")
        return pred, result
