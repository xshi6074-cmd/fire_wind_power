"""Model loading and LoRA arm attachment with hard verification.

Arm definitions are verified against the live module tree, never guessed:
- timesfm25 attn_qkvo: model.layers.{i}.self_attn.{q,k,v,o}_proj  (80 modules)
- timesfm25 out_proj:  output_projection_{point,quantiles}.output_layer (2 modules);
  both heads receive non-zero gradient from the native loss (verified
  empirically 2026-11-26 on the pinned revision), so both final output_layers
  are legitimately trainable; input/residual sublayers are NOT touched.
- chronos2 attn_qkvo:  encoder.block.{i}.layer.{0,1}.self_attention.{q,k,v,o}
  (96 modules; time + group attention together form the single arm)
- chronos2 out_proj:   output_patch_embedding.output_layer only (1 module);
  input_patch_embedding siblings are excluded by exact-suffix matching.
"""

import torch

EXPECTED_COUNTS = {
    ("timesfm25", "attn_qkvo"): 80,
    ("timesfm25", "out_proj"): 2,
    ("chronos2", "attn_qkvo"): 96,
    ("chronos2", "out_proj"): 1,
}

ARM_TARGETS = {
    ("timesfm25", "attn_qkvo"): ["q_proj", "k_proj", "v_proj", "o_proj"],
    ("timesfm25", "out_proj"): ["output_projection_point.output_layer",
                                "output_projection_quantiles.output_layer"],
    ("chronos2", "attn_qkvo"): ["self_attention.q", "self_attention.k",
                                "self_attention.v", "self_attention.o"],
    ("chronos2", "out_proj"): ["output_patch_embedding.output_layer"],
}


def load_base_model(base, snapshot, device="cpu", dtype=torch.float32):
    if base == "timesfm25":
        from transformers import TimesFm2_5ModelForPrediction
        model = TimesFm2_5ModelForPrediction.from_pretrained(snapshot, dtype=dtype)
    elif base == "chronos2":
        from chronos.chronos2 import Chronos2Pipeline
        model = Chronos2Pipeline.from_pretrained(snapshot).model
    else:
        raise ValueError(base)
    return model.to(device)


def _peft_match(name, target):
    return name == target or name.endswith("." + target)


def resolve_targets(model, base, arm):
    targets = ARM_TARGETS[(base, arm)]
    matched = [n for n, _ in model.named_modules()
               if any(_peft_match(n, t) for t in targets)]
    expected = EXPECTED_COUNTS[(base, arm)]
    if len(matched) != expected:
        raise AssertionError(
            f"{base}/{arm}: matched {len(matched)} modules, expected {expected}: {matched}")
    other_arm = "out_proj" if arm == "attn_qkvo" else "attn_qkvo"
    other = [n for n, _ in model.named_modules()
             if any(_peft_match(n, t) for t in ARM_TARGETS[(base, other_arm)])]
    overlap = set(matched) & set(other)
    if overlap:
        raise AssertionError(f"{base}: arms not mutually exclusive: {overlap}")
    return matched


def attach_lora(model, base, arm, lora_cfg):
    from peft import LoraConfig, get_peft_model
    matched = resolve_targets(model, base, arm)
    cfg = LoraConfig(r=lora_cfg["r"], lora_alpha=lora_cfg["alpha"],
                     lora_dropout=lora_cfg["dropout"], bias=lora_cfg["bias"],
                     target_modules=ARM_TARGETS[(base, arm)])
    peft_model = get_peft_model(model, cfg)
    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in peft_model.parameters() if not p.requires_grad)
    if trainable == 0:
        raise AssertionError("LoRA attached but no trainable parameters")
    report = {"matched_modules": matched, "n_matched": len(matched),
              "trainable_params": trainable, "frozen_params": frozen}
    return peft_model, report


def check_update_and_reload(peft_model, base, arm, snapshot, lora_cfg,
                            make_batch, device="cpu", tol=1e-4):
    """One real optimizer step: base weights must not change, LoRA weights must
    change; adapter save -> fresh-base reload must reproduce predictions."""
    import tempfile
    before_lora = {n: p.detach().clone() for n, p in peft_model.named_parameters()
                   if "lora_" in n}
    before_base = {n: p.detach().clone() for n, p in peft_model.named_parameters()
                   if "lora_" not in n and p.requires_grad is False
                   and n.endswith("weight")}
    sample_base = dict(list(before_base.items())[:50])

    batch = make_batch()
    loss = batch_loss(peft_model, base, batch)
    opt = torch.optim.AdamW([p for p in peft_model.parameters() if p.requires_grad], lr=1e-5)
    loss.backward()
    base_with_grad = [n for n, p in peft_model.named_parameters()
                      if "lora_" not in n and p.grad is not None and p.grad.abs().sum() > 0]
    if base_with_grad:
        raise AssertionError(f"frozen base parameters received gradients: {base_with_grad[:5]}")
    opt.step()

    moved = [n for n, p in peft_model.named_parameters()
             if "lora_" in n and not torch.equal(p.detach(), before_lora[n])]
    if not moved:
        raise AssertionError("LoRA parameters did not update after one step")
    drift = [n for n, p in peft_model.named_parameters()
             if n in sample_base and not torch.equal(p.detach(), sample_base[n])]
    if drift:
        raise AssertionError(f"frozen base weights changed: {drift[:5]}")

    with torch.no_grad():
        pred_before = predict_windows(peft_model, base, [batch], device)
    with tempfile.TemporaryDirectory() as tmp:
        peft_model.save_pretrained(tmp)
        fresh = load_base_model(base, snapshot, device=device)
        from peft import PeftModel
        reloaded = PeftModel.from_pretrained(fresh, tmp)
        resolve_targets(reloaded, base, arm)
        with torch.no_grad():
            pred_after = predict_windows(reloaded, base, [batch], device)
    diff = (pred_before - pred_after).abs().max().item()
    if diff > tol:
        raise AssertionError(f"adapter save/reload prediction diff {diff} > {tol}")
    return {"lora_modules_updated": len(moved), "reload_max_abs_diff": diff}


def _timesfm25_loss_masked(model, past, fut, mask):
    """TimesFM 2.5 native training loss restricted to valid label positions:
    normalized-space MSE on the decode channel + pinball loss on the other
    quantile channels, exactly as TimesFm2_5ModelForPrediction.forward
    computes it, but averaged over masked-in positions only. The transformers
    forward(future_values=...) takes no target mask, so NaN labels at
    masked-out points would poison the loss with NaN gradients. Replicates
    the pinned revision's math (incl. flip invariance and the continuous
    quantile head); equals out.loss when the mask is all-True."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    cfg = base.config
    ctx = cfg.context_length
    dev = next(model.parameters()).device
    inputs = [p[-ctx:] for p in past]
    input_ts, input_padding = base._preprocess(inputs, context_len=ctx)
    input_ts = input_ts.to(dev)
    input_padding = input_padding.to(dev)
    mu = input_ts.mean(dim=1, keepdim=True)
    sigma = input_ts.std(dim=1, keepdim=True)
    norm_ts = base.model._revin(input_ts, mu, sigma, reverse=False)
    pf, qs, _ = base._decode_and_project(norm_ts, input_padding)
    if cfg.force_flip_invariance:
        pf_f, qs_f, _ = base._decode_and_project(-norm_ts, input_padding)

        def _flip_quantiles(x):
            return torch.cat([x[..., :1], torch.flip(x[..., 1:], dims=(-1,))], dim=-1)

        pf = (pf - _flip_quantiles(pf_f)) / 2
        qs = (qs - _flip_quantiles(qs_f)) / 2
    horizon = min(base.horizon_len, pf.shape[1])
    full_forecast = pf[:, :horizon, :].clone()
    median_index = min(cfg.decode_index, full_forecast.shape[-1] - 1)
    if cfg.use_continuous_quantile_head:
        max_qh = min(horizon, qs.shape[1])
        for idx, _ in enumerate(cfg.quantiles, start=1):
            if idx == median_index or idx >= full_forecast.shape[-1]:
                continue
            full_forecast[:, :max_qh, idx] = (
                qs[:, :max_qh, idx] - qs[:, :max_qh, median_index]
                + full_forecast[:, :max_qh, median_index])
    norm_preds = full_forecast[:, : fut.shape[1]]
    safe_sigma = torch.where(sigma < base.model.tolerance,
                             torch.ones_like(sigma), sigma)
    norm_tgt = (torch.nan_to_num(fut, nan=0.0) - mu) / safe_sigma
    denom = mask.sum().clamp(min=1.0)
    decode = min(cfg.decode_index, norm_preds.shape[-1] - 1)
    mse = (((norm_preds[:, :, decode] - norm_tgt) * mask) ** 2).sum() / denom
    q_idx = [i for i in range(norm_preds.shape[-1]) if i != decode]
    if not q_idx:
        return mse
    q_losses = []
    for k, ch in enumerate(q_idx):
        q = cfg.quantiles[k]
        errors = norm_tgt - norm_preds[:, :, ch]
        pinball = torch.maximum((q - 1) * errors, q * errors)
        q_losses.append((pinball * mask).sum() / denom)
    return mse + torch.stack(q_losses).mean()


def batch_loss(model, base, batch):
    device = next(model.parameters()).device
    if base == "timesfm25":
        past = [torch.as_tensor(h, dtype=torch.float32, device=device)
                for h in batch["hist"]]
        fut = torch.as_tensor(batch["label"][:, :128], dtype=torch.float32,
                              device=device)
        mask = torch.as_tensor(batch["label_mask"][:, :128],
                               dtype=torch.float32, device=device)
        mask = mask * torch.isfinite(fut)
        if bool(mask.all()):
            out = model(past, future_values=fut)
            return out.loss
        return _timesfm25_loss_masked(model, past, fut, mask)
    context = torch.as_tensor(batch["hist"], dtype=torch.float32, device=device)
    target = torch.as_tensor(batch["label"], dtype=torch.float32, device=device)
    mask = torch.as_tensor(batch["label_mask"], dtype=torch.float32, device=device)
    out = model(context, context_mask=torch.ones_like(context),
                num_output_patches=9, future_target=target, future_target_mask=mask)
    return out.loss


@torch.no_grad()
def predict_windows(model, base, batches, device=None):
    """144-point point predictions on CPU. TimesFM: native 128-point head +
    one autoregressive extension call for points 129-144 (no zero padding).
    Chronos: median of native quantile_preds. Inputs follow the model's
    device; the returned tensor is always on CPU so downstream numpy
    conversion works for both CPU and CUDA models."""
    device = next(model.parameters()).device
    preds = []
    for batch in batches:
        if base == "timesfm25":
            past = [torch.as_tensor(h, dtype=torch.float32, device=device) for h in batch["hist"]]
            out1 = model(past)
            mean1 = out1.mean_predictions  # (B, 128)
            ctx2 = torch.cat([torch.as_tensor(batch["hist"], dtype=torch.float32, device=device),
                              mean1], dim=1)
            out2 = model([ctx2[i] for i in range(ctx2.shape[0])])
            preds.append(torch.cat([mean1, out2.mean_predictions[:, :16]], dim=1))
        else:
            context = torch.as_tensor(batch["hist"], dtype=torch.float32, device=device)
            out = model(context, context_mask=torch.ones_like(context), num_output_patches=9)
            q = out.quantile_preds  # (B, n_quantiles, 144)
            median = q.shape[1] // 2
            preds.append(q[:, median, :])
    return torch.cat(preds, dim=0).cpu()
