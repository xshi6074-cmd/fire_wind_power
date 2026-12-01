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

import os

import torch

# Training path for timesfm25 masked loss (user-approved 2026-12-01):
# "shortctx448_lossrecon_v1" = official forecast_context_len=448 forward
# (truncate_negative=False) + masked loss reconstructed in the ORIGINAL
# 16k-normalized scale from physical full_predictions. Evidence:
# logs/tfm25_loss_recon_v2.json. Set KP_TF25_TRAIN_PATH=legacy16k to fall
# back to the original 16k masked loss. Recorded in every train summary.
TF25_TRAIN_PATH = os.environ.get("KP_TF25_TRAIN_PATH",
                                 "shortctx448_lossrecon_v1")
# 24h (H=144) path (2026-12-01): two differentiable forwards - native 128 +
# autoregressive extension whose history is the model's OWN mean prediction
# (never ground truth); patch alignment follows the ACTUAL context length
# each call (432->448, 560->576); masked loss reconstructed in the original
# 16k-normalized scale per forward (mu cancels, MSE/sigma^2, pinball/sigma),
# last 16 points genuinely supervised with gradients.
TF25_AR144_PATH = "shortctx448_ar144_v1"


def _tf25_align_ctx(n):
    return ((n + 31) // 32) * 32


def _tf25_official_stats(base, past_list):
    """mu/sigma of the OFFICIAL 16k-padded input (padding-inclusive), the
    scale the original masked loss used."""
    cfg = base.config
    inputs = [p[-cfg.context_length:] for p in past_list]
    input_ts, _ = base._preprocess(inputs, context_len=cfg.context_length)
    mu = input_ts.mean(dim=1, keepdim=True)
    sigma = input_ts.std(dim=1, keepdim=True)
    return mu, sigma


def _timesfm25_loss_masked_ar144(model, past, fut, mask):
    """shortctx448_ar144_v1: full 144-point masked loss for TimesFM2.5."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    cfg = base.config
    dev = next(model.parameters()).device
    past_list = [torch.as_tensor(p, dtype=torch.float32, device=dev)
                 for p in past]
    mu1, sigma1 = _tf25_official_stats(base, past_list)
    out1 = model(past_list,
                 forecast_context_len=_tf25_align_ctx(past_list[0].shape[0]),
                 truncate_negative=False)
    fp1 = out1.full_predictions            # (b, 128, C) physical
    mean1 = out1.mean_predictions          # (b, 128) physical, differentiable
    past2 = [torch.cat([past_list[i], mean1[i]]) for i in range(len(past_list))]
    mu2, sigma2 = _tf25_official_stats(base, past2)
    out2 = model(past2, forecast_context_len=_tf25_align_ctx(past2[0].shape[0]),
                 truncate_negative=False)
    n_ext = fut.shape[1] - fp1.shape[1]
    fp2 = out2.full_predictions[:, :n_ext, :]   # points 129..144
    fp = torch.cat([fp1, fp2], dim=1)           # (b, 144, C)
    # per-segment normalization scale (mu cancels inside the error)
    sigma = torch.cat([
        sigma1.expand(-1, fp1.shape[1]).unsqueeze(-1),
        sigma2.expand(-1, fp2.shape[1]).unsqueeze(-1)], dim=1)  # (b,144,1)
    safe_sigma = torch.where(sigma < base.model.tolerance,
                             torch.ones_like(sigma), sigma)
    fut_safe = torch.nan_to_num(fut, nan=0.0)
    err = (fp - fut_safe.unsqueeze(-1)) / safe_sigma
    denom = mask.sum().clamp(min=1.0)
    decode = min(cfg.decode_index, fp.shape[-1] - 1)
    mse = ((err[:, :, decode] ** 2) * mask).sum() / denom
    q_idx = [i for i in range(fp.shape[-1]) if i != decode]
    if not q_idx:
        loss = mse
    else:
        ql = []
        for k, ch in enumerate(q_idx):
            q = cfg.quantiles[k]
            e = -err[:, :, ch]
            ql.append((torch.maximum((q - 1) * e, q * e) * mask).sum() / denom)
        loss = mse + torch.stack(ql).mean()
    if not torch.isfinite(loss):
        raise RuntimeError(
            f"shortctx448_ar144_v1 non-finite loss: mse={float(mse)} "
            f"fp finite={bool(torch.isfinite(fp).all())} "
            f"fut NaN={int((~torch.isfinite(fut)).sum())} "
            f"mask sum={int(mask.sum())}")
    return loss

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
                            make_batch, device="cpu", tol=1e-4, horizon=None):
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
    nonfinite = [n for n, p in peft_model.named_parameters()
                 if "lora_" in n and not torch.isfinite(p.detach()).all()]
    if nonfinite:
        raise AssertionError(f"LoRA parameters became non-finite after one "
                             f"step: {nonfinite[:5]}")
    drift = [n for n, p in peft_model.named_parameters()
             if n in sample_base and not torch.equal(p.detach(), sample_base[n])]
    if drift:
        raise AssertionError(f"frozen base weights changed: {drift[:5]}")

    with torch.no_grad():
        pred_before = predict_windows(peft_model, base, [batch], device,
                                      horizon=horizon)
    check_slice = pred_before[:, :horizon] if horizon else pred_before
    if not torch.isfinite(check_slice).all():
        raise AssertionError("predictions before reload are non-finite")
    with tempfile.TemporaryDirectory() as tmp:
        peft_model.save_pretrained(tmp)
        fresh = load_base_model(base, snapshot, device=device)
        from peft import PeftModel
        reloaded = PeftModel.from_pretrained(fresh, tmp)
        resolve_targets(reloaded, base, arm)
        with torch.no_grad():
            pred_after = predict_windows(reloaded, base, [batch], device,
                                         horizon=horizon)
    if horizon:
        pred_before = pred_before[:, :horizon]
        pred_after = pred_after[:, :horizon]
    diff = (pred_before - pred_after).abs().max().item()
    if diff != diff:  # NaN must fail, never vacuously pass
        raise AssertionError("adapter save/reload prediction diff is NaN")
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


def _timesfm25_loss_masked_shortctx(model, past, fut, mask):
    """shortctx448_lossrecon_v1 (user-approved 2026-12-01).

    Official forecast_context_len=448 forward with truncate_negative=False;
    the masked loss is reconstructed in the ORIGINAL 16k-normalized scale
    from the physical full_predictions: normalized error =
    (physical_pred - label) / sigma_16k (mu cancels), MSE / sigma^2, pinball
    / sigma, identical mask and channel mapping as _timesfm25_loss_masked.
    Keeps the 432-point real history and the original loss scale; only the
    encoder input length changes (448 = 14 patches instead of 512)."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    cfg = base.config
    inputs = [p[-cfg.context_length:] for p in past]
    input_ts, _ = base._preprocess(inputs, context_len=cfg.context_length)
    mu = input_ts.mean(dim=1, keepdim=True)
    sigma = input_ts.std(dim=1, keepdim=True)
    out = model(past, forecast_context_len=448, truncate_negative=False)
    fp = out.full_predictions  # (b, 128, C) physical, unclamped
    decode = min(cfg.decode_index, fp.shape[-1] - 1)
    safe_sigma = torch.where(sigma < base.model.tolerance,
                             torch.ones_like(sigma), sigma)
    # masked-out label positions carry NaN; sanitize BEFORE the error term
    # (NaN * 0 = NaN would poison loss/gradients - the 2026-12-01 smoke
    # failure). The old masked loss does the same via nan_to_num.
    fut_safe = torch.nan_to_num(fut, nan=0.0)
    err = (fp - fut_safe.unsqueeze(-1)) / safe_sigma.unsqueeze(-1)
    denom = mask.sum().clamp(min=1.0)
    mse = ((err[:, :, decode] ** 2) * mask).sum() / denom
    q_idx = [i for i in range(fp.shape[-1]) if i != decode]
    if not q_idx:
        loss = mse
    else:
        q_losses = []
        for k, ch in enumerate(q_idx):
            q = cfg.quantiles[k]
            e = -err[:, :, ch]  # (label - pred) / sigma
            pinball = torch.maximum((q - 1) * e, q * e)
            q_losses.append((pinball * mask).sum() / denom)
        loss = mse + torch.stack(q_losses).mean()
    if not torch.isfinite(loss):
        raise RuntimeError(
            f"shortctx448_lossrecon_v1 produced a non-finite loss: "
            f"mse={float(mse)}; fp finite={bool(torch.isfinite(fp).all())} "
            f"fut NaN={int((~torch.isfinite(fut)).sum())} "
            f"mask sum={int(mask.sum())}")
    return loss


def batch_loss(model, base, batch):
    device = next(model.parameters()).device
    if base == "timesfm25":
        past = [torch.as_tensor(h, dtype=torch.float32, device=device)
                for h in batch["hist"]]
        full_fut = torch.as_tensor(batch["label"], dtype=torch.float32,
                                   device=device)
        full_mask = torch.as_tensor(batch["label_mask"], dtype=torch.float32,
                                    device=device)
        full_mask = full_mask * torch.isfinite(full_fut)
        # task horizon = last supervised lead position in this batch. The old
        # code sliced label[:, :128] unconditionally, silently restricting
        # 24h training to 128 points; route by the actual supervised span.
        if bool(full_mask.any()):
            h_task = int(full_mask.any(dim=0).nonzero().max().item()) + 1
        else:
            h_task = 128
        if h_task > 128:
            # 24h: the native head emits 128 points; the AR144 path adds a
            # differentiable second forward (own predictions as history) so
            # points 129-144 are genuinely supervised.
            return _timesfm25_loss_masked_ar144(model, past, full_fut,
                                                full_mask)
        fut = full_fut[:, :128]
        mask = full_mask[:, :128]
        if bool(mask.all()):
            out = model(past, future_values=fut)
            return out.loss
        if TF25_TRAIN_PATH == "shortctx448_lossrecon_v1":
            return _timesfm25_loss_masked_shortctx(model, past, fut, mask)
        return _timesfm25_loss_masked(model, past, fut, mask)
    context = torch.as_tensor(batch["hist"], dtype=torch.float32, device=device)
    target = torch.as_tensor(batch["label"], dtype=torch.float32, device=device)
    mask = torch.as_tensor(batch["label_mask"], dtype=torch.float32, device=device)
    out = model(context, context_mask=torch.ones_like(context),
                num_output_patches=9, future_target=target, future_target_mask=mask)
    return out.loss


@torch.no_grad()
def predict_windows(model, base, batches, device=None, horizon=None):
    """144-point point predictions on CPU. TimesFM: native 128-point head +
    one autoregressive extension call for points 129-144 (no zero padding).
    Chronos: median of native quantile_preds. Inputs follow the model's
    device; the returned tensor is always on CPU so downstream numpy
    conversion works for both CPU and CUDA models.

    Unified short-H path (shortctx448_prefix_v1, user-approved 2026-12-01):
    for timesfm25 with horizon <= 128, a single official
    forecast_context_len=448 forward (truncate_negative=False) already covers
    the requested horizon; positions beyond horizon are NaN-padded and every
    downstream consumer indexes by label_mask first. Used by training
    validation, update/reload checks and formal eval alike."""
    device = next(model.parameters()).device
    preds = []
    for batch in batches:
        if base == "timesfm25":
            past = [torch.as_tensor(h, dtype=torch.float32, device=device) for h in batch["hist"]]
            if horizon is not None and horizon <= 128:
                out1 = model(past, forecast_context_len=448,
                             truncate_negative=False)
                m1 = out1.mean_predictions[:, :horizon]
                pad = torch.full((m1.shape[0], 144 - horizon), float("nan"),
                                 dtype=m1.dtype, device=m1.device)
                preds.append(torch.cat([m1, pad], dim=1))
                continue
            # 24h path (shortctx448_ar144_v1): native 128 at the aligned
            # short context (432->448), then one autoregressive forward whose
            # history is the model's OWN mean prediction (560->576 aligned),
            # never ground truth. truncate_negative=False per the no-
            # truncation protocol (clamp never fired on residual data -
            # logs/tfm25_truncation_audit.json).
            out1 = model(past, forecast_context_len=_tf25_align_ctx(
                past[0].shape[0]), truncate_negative=False)
            mean1 = out1.mean_predictions  # (B, 128)
            ctx2 = torch.cat([torch.as_tensor(batch["hist"], dtype=torch.float32, device=device),
                              mean1], dim=1)
            out2 = model([ctx2[i] for i in range(ctx2.shape[0])],
                         forecast_context_len=_tf25_align_ctx(ctx2.shape[1]),
                         truncate_negative=False)
            preds.append(torch.cat([mean1, out2.mean_predictions[:, :16]], dim=1))
        else:
            context = torch.as_tensor(batch["hist"], dtype=torch.float32, device=device)
            out = model(context, context_mask=torch.ones_like(context), num_output_patches=9)
            q = out.quantile_preds  # (B, n_quantiles, 144)
            median = q.shape[1] // 2
            preds.append(q[:, median, :])
    return torch.cat(preds, dim=0).cpu()
