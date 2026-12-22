import torch
import os


def _last_layers_cls_attn(att_list, n_last=4):
    stack = torch.stack(att_list[-n_last:], dim=1)
    return stack.mean(dim=1).mean(dim=1).float()


def relevance_entropy(rel, tau=0.05, eps=1e-12):
    """Normalized entropy of the question->token relevance distribution (low = concentrated)."""
    p = torch.softmax(rel / tau, dim=-1)
    H = -(p * (p + eps).log()).sum(dim=-1)
    N = rel.shape[-1]
    return H / torch.log(torch.tensor(float(N), device=rel.device))


def valid_mask_from_image_size(image_size, grid=24, S=336, device="cuda"):
    """Boolean mask (grid*grid,) of patches that are real image (not LLaVA square-pad)."""
    orig_w, orig_h = image_size
    patch = S / grid
    ys = torch.arange(grid, device=device).view(grid, 1).expand(grid, grid)
    xs = torch.arange(grid, device=device).view(1, grid).expand(grid, grid)
    cx = (xs + 0.5) * patch
    cy = (ys + 0.5) * patch
    if orig_w >= orig_h:
        pad_top = (orig_w - orig_h) / 2.0
        y0 = pad_top / orig_w * S
        y1 = (pad_top + orig_h) / orig_w * S
        in_valid = (cy >= y0) & (cy <= y1)
    else:
        pad_left = (orig_h - orig_w) / 2.0
        x0 = pad_left / orig_h * S
        x1 = (pad_left + orig_w) / orig_h * S
        in_valid = (cx >= x0) & (cx <= x1)
    return in_valid.reshape(-1)


def build_candidates(model, images, question=None):
    """Per-token query relevance (ins_score), CLS saliency (importance),
    token-token cosine similarity, and LLM-space image features."""
    vt = model.get_model().get_vision_tower()
    B = images.shape[0]
    N = vt.num_patches_per_side ** 2
    image_out, image_embeds_all, text_embeds = vt(
        images, output_attentions=True, return_all_attentions=True, texts=question)
    feats_all, att_all = image_out
    feats_base = feats_all[:B]
    importance = _last_layers_cls_attn([a[:B] for a in att_all])              # (B,N) CLS->patch attention = saliency
    proj_dtype = next(model.get_model().mm_projector.parameters()).dtype
    image_features = model.get_model().mm_projector(feats_base.to(proj_dtype))  # (B,N,D) LLM-space
    norm = (image_features / image_features.norm(dim=-1, keepdim=True)).float()
    similarity = torch.matmul(norm, norm.transpose(1, 2))                     # (B,N,N) token-token cosine
    ie = image_embeds_all[:B].float()
    te = text_embeds.float()
    ie = ie / ie.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    te = te / te.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    rel = torch.matmul(ie, te.t())
    rel = (-rel).mean(dim=-1)                                                 # query relevance (negation intentional)
    ins_score = (rel - rel.min() + 1e-6) / (rel.max() - rel.min())            # min-max -> [0,1]
    return image_features, similarity, ins_score, N, importance


def run_complementary_pruning(model, images, question=None,
                              visual_token_num=64, image_sizes=None):
    """SHARP: relevance top-T (E0) + context restoration (alpha) + attenuation (beta, Eq 6)."""
    image_features, similarity, ins_score, N, importance = build_candidates(model, images, question=question)
    B, device = image_features.shape[0], image_features.device

    # drop LLaVA square-pad patches from evidence (ins_score) + saliency (importance)
    if image_sizes is not None:
        _vm = valid_mask_from_image_size(image_sizes[0], grid=int(round(N ** 0.5)), S=336, device=device)
        for b in range(B):
            ins_score[b].masked_fill_(~_vm, float("-inf"))
            importance[b].masked_fill_(~_vm, 0.0)

    T = int(visual_token_num)
    alpha = float(os.environ.get("RSR_SWAP_MAX", "0.25"))   # context restoration budget: n_s = round(alpha*T*C)
    beta  = float(os.environ.get("RSR_BETA", "0.5"))        # attenuation coeff (Eq 6): n_h = round(beta*T*C), (1 - beta*C)
    index_masks = torch.zeros(B, N, dtype=torch.bool, device=device)
    for b in range(B):
        rel_full = torch.topk(ins_score[b], T).indices          # E0 = top-T relevance, sorted desc
        S = similarity[b]
        kr = ins_score[b][rel_full]; kr = (kr - kr.min()) / (kr.max() - kr.min() + 1e-6)
        c_ent = float(relevance_entropy(kr.unsqueeze(0))[0])
        if c_ent != c_ent:                                
            c_ent = 0.5
        C = 1.0 - c_ent                                         # relevance concentration

        # context restoration: drop lowest-relevance n_s from E0, replace with salient non-redundant scene tokens
        n_s = max(0, min(int(round(alpha * T * C)), T - 1))
        if n_s > 0:
            rel_sel = rel_full[:T - n_s]
            sim = S[:, rel_sel].max(dim=1).values
            audit = (importance[b] * (1.0 - sim)).clone()
            audit[rel_full] = -float("inf")
            ctx_sel = torch.topk(audit, n_s).indices
            sel = torch.cat([rel_sel, ctx_sel])
        else:
            sel = rel_full

        # attenuation (Eq 6): scale top-n_h most-relevant embeddings by (1 - beta*C)
        n_h = int(round(beta * T * C))
        if n_h > 0:
            tgt = rel_full[:n_h]
            image_features[b, tgt] = image_features[b, tgt] * (1.0 - beta * C)

        index_masks[b, sel] = True
    model._last_ntok = int(index_masks[B - 1].sum().item())
    return image_features, index_masks
