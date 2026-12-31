"""Chronos-2 单卡训练精度策略。默认策略只检查 Trainer，不覆盖框架参数。"""

PRECISIONS = ("default", "fp32", "bf16")


def expected_flags(precision, device):
    """当前 Chronos-2 环境中 A800 和 950DT 的预期 Trainer 参数。"""
    backend = device.split(":")[0]
    if precision not in PRECISIONS or backend not in ("cuda", "npu"):
        raise ValueError(f"不支持的训练精度或设备：{precision}, {device}")
    mixed = precision == "bf16" or (precision == "default" and backend == "cuda")
    return dict(fp16=False, bf16=mixed, tf32=mixed and backend == "cuda")


def configure_training(precision, device, torch):
    if precision == "default":
        return {}
    flags = expected_flags(precision, device)
    if device.startswith("npu"):
        torch.npu.matmul.allow_hf32 = flags["bf16"]
        torch.npu.conv.allow_hf32 = flags["bf16"]
    elif precision == "fp32":
        torch.backends.fp32_precision = "ieee"
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.fp32_precision = "ieee"
    return flags


def check_training_precision(precision, device, audit):
    expected = expected_flags(precision, device)
    actual = {k: audit[k] for k in expected}
    if actual != expected or audit["dtype"] != "torch.float32":
        raise RuntimeError(f"训练精度不符：{precision} {device} 预期 {expected}，"
                           f"实际 {actual}，模型参数 {audit['dtype']}")
