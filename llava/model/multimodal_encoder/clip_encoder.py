import torch
import torch.nn as nn

from transformers import CLIPVisionModel, CLIPVisionConfig, CLIPImageProcessor
from transformers import (
        CLIPVisionModelWithProjection,
        CLIPTextConfig, CLIPTokenizerFast, CLIPTextModel, CLIPTextModelWithProjection,
    )

class CLIPVisionTower(nn.Module):
    def __init__(self, vision_tower, args, delay_load=False):
        super().__init__()

        self.is_loaded = False

        self.vision_tower_name = vision_tower
        self.select_layer = args.mm_vision_select_layer
        self.select_feature = getattr(args, 'mm_vision_select_feature', 'patch')

        if not delay_load:
            self.load_model()
        elif getattr(args, 'unfreeze_mm_vision_tower', False):
            self.load_model()
        else:
            self.cfg_only = CLIPVisionConfig.from_pretrained(self.vision_tower_name)

    def load_model(self, device_map=None):
        if self.is_loaded:
            print('{} is already loaded, `load_model` called again, skipping.'.format(self.vision_tower_name))
            return

        self.image_processor = CLIPImageProcessor.from_pretrained(self.vision_tower_name)
        self.vision_tower = CLIPVisionModel.from_pretrained(self.vision_tower_name, device_map=device_map)
        self.vision_tower.requires_grad_(False)

        self.is_loaded = True

    def load_text_tower(self, device_map=None):
        CLIPVisionModelWithProjection._no_split_modules = ['CLIPEncoderLayer']
        vision_tower_with_projection = CLIPVisionModelWithProjection.from_pretrained(self.vision_tower_name,device_map=device_map)
        self.vision_tower.visual_projection = vision_tower_with_projection.visual_projection

        self.text_tokenizer = CLIPTokenizerFast.from_pretrained(self.vision_tower_name)
        self.text_tower = CLIPTextModelWithProjection.from_pretrained(self.vision_tower_name, device_map=device_map)
        self.text_tower.requires_grad_(False)

        self.max_position_embeddings = self.text_tower.config.max_position_embeddings

    # Select image features and attentions
    def feature_select(self, image_forward_outs, output_attentions=False, return_all_attentions=False):
        image_features = image_forward_outs.hidden_states[self.select_layer] 
        if return_all_attentions:
            all_attns = image_forward_outs.attentions 
            if self.select_feature == 'patch':
                image_features = image_features[:, 1:] 
                all_cls_attns = [attn[:, :, 0, 1:] for attn in all_attns] 
            elif self.select_feature == 'cls_patch':
                all_cls_attns = all_attns
            else:
                raise ValueError(f'Unexpected select feature: {self.select_feature}')
            return image_features, all_cls_attns
        else:
            if output_attentions:
                image_attentions = image_forward_outs.attentions[self.select_layer]
            if self.select_feature == 'patch':
                image_features = image_features[:, 1:]
                if output_attentions:
                    image_attentions = image_attentions[:, :, 0, 1:]
            elif self.select_feature == 'cls_patch':
                image_features = image_features
                if output_attentions:
                    image_attentions = image_attentions
            else:
                raise ValueError(f'Unexpected select feature: {self.select_feature}')
            if output_attentions:
                return image_features, image_attentions
            return image_features

    # Get image features and attentions + text tower
    @torch.no_grad()
    def forward(self, images, output_attentions=False, return_all_attentions=False, texts=None):
        if isinstance(images, list):
            image_features = []
            image_attns_all = [] if return_all_attentions else None
            need_attn = output_attentions or return_all_attentions
            # need_attn = output_attentions
            for image in images:
                image_forward_out = self.vision_tower(
                    image.to(device=self.device, dtype=self.dtype).unsqueeze(0),
                    output_hidden_states=True,
                    output_attentions=need_attn
                )
                out = self.feature_select(
                    image_forward_out,
                    output_attentions=output_attentions,
                    return_all_attentions=return_all_attentions
                )

                if return_all_attentions:
                    feats, all_cls_attns = out
                    image_features.append(feats.to(image.dtype))
                    image_attns_all.append(all_cls_attns)
                else:
                    image_features.append(out.to(image.dtype))

            return (image_features, image_attns_all) if return_all_attentions else image_features

        image_stream = torch.cuda.Stream()
        text_stream = torch.cuda.Stream()
        need_attn = output_attentions or return_all_attentions

        with torch.cuda.stream(image_stream):
            image_forward_outs = self.vision_tower(
                images.to(device=self.device, dtype=self.dtype),
                output_hidden_states=True,
                output_attentions=need_attn
            )
            image_features = self.feature_select(
                image_forward_outs,
                output_attentions=output_attentions,
                return_all_attentions=return_all_attentions
            )

        text_embeds = None
        if texts is not None:
            with torch.cuda.stream(text_stream):
                text_inputs = self.text_tokenizer(text=texts, return_tensors="pt")
                text_segment = (text_inputs.input_ids.shape[1] - 1) // self.max_position_embeddings + 1
                text_padding = self.max_position_embeddings * text_segment - text_inputs.input_ids.shape[1]
                text_inputs = {
                    k: torch.cat([v, v.new_zeros((v.shape[0], text_padding))], dim=1)
                    .reshape(-1, self.max_position_embeddings)
                    .to(device=self.device)
                    for k, v in text_inputs.items()
                }
                text_embeds = self.text_tower(**text_inputs).text_embeds

        torch.cuda.synchronize()

        if texts is None:
            return image_features

        base_feats = image_features[0] if isinstance(image_features, tuple) else image_features
        image_embeds = self.vision_tower.vision_model.post_layernorm(base_feats)
        image_embeds = self.vision_tower.visual_projection(image_embeds.float())

        return (image_features, image_embeds, text_embeds)

    @property
    def dummy_feature(self):
        return torch.zeros(1, self.hidden_size, device=self.device, dtype=self.dtype)

    @property
    def dtype(self):
        return self.vision_tower.dtype

    @property
    def device(self):
        return self.vision_tower.device

    @property
    def config(self):
        if self.is_loaded:
            return self.vision_tower.config
        else:
            return self.cfg_only

    @property
    def hidden_size(self):
        return self.config.hidden_size

    @property
    def num_patches_per_side(self):
        return self.config.image_size // self.config.patch_size

    @property
    def num_patches(self):
        return (self.config.image_size // self.config.patch_size) ** 2



class CLIPVisionTowerS2(CLIPVisionTower):
    def __init__(self, vision_tower, args, delay_load=False):
        super().__init__(vision_tower, args, delay_load)

        self.s2_scales = getattr(args, 's2_scales', '336,672,1008')
        self.s2_scales = list(map(int, self.s2_scales.split(',')))
        self.s2_scales.sort()
        self.s2_split_size = self.s2_scales[0]
        self.s2_image_size = self.s2_scales[-1]

        try:
            from s2wrapper import forward as multiscale_forward
        except ImportError:
            raise ImportError('Package s2wrapper not found! Please install by running: \npip install git+https://github.com/bfshi/scaling_on_scales.git')
        self.multiscale_forward = multiscale_forward

        # change resize/crop size in preprocessing to the largest image size in s2_scale
        if not delay_load or getattr(args, 'unfreeze_mm_vision_tower', False):
            self.image_processor.size['shortest_edge'] = self.s2_image_size
            self.image_processor.crop_size['height'] = self.image_processor.crop_size['width'] = self.s2_image_size

    def load_model(self, device_map=None):
        if self.is_loaded:
            print('{} is already loaded, `load_model` called again, skipping.'.format(self.vision_tower_name))
            return

        self.image_processor = CLIPImageProcessor.from_pretrained(self.vision_tower_name)
        self.vision_tower = CLIPVisionModel.from_pretrained(self.vision_tower_name, device_map=device_map)
        self.vision_tower.requires_grad_(False)

        self.image_processor.size['shortest_edge'] = self.s2_image_size
        self.image_processor.crop_size['height'] = self.image_processor.crop_size['width'] = self.s2_image_size

        self.is_loaded = True

    @torch.no_grad()
    def forward_feature(self, images):
        image_forward_outs = self.vision_tower(images.to(device=self.device, dtype=self.dtype), output_hidden_states=True)
        image_features = self.feature_select(image_forward_outs).to(images.dtype)
        return image_features

    @torch.no_grad()
    def forward(self, images):
        if type(images) is list:
            image_features = []
            for image in images:
                image_feature = self.multiscale_forward(self.forward_feature, image.unsqueeze(0), img_sizes=self.s2_scales, max_split_size=self.s2_split_size)
                image_features.append(image_feature)
        else:
            image_features = self.multiscale_forward(self.forward_feature, images, img_sizes=self.s2_scales, max_split_size=self.s2_split_size)

        return image_features

    @property
    def hidden_size(self):
        return self.config.hidden_size * len(self.s2_scales)

def inject_csa_into_hf_clip_vision(vision_tower, which="last"):
    enc_layers = vision_tower.vision_model.encoder.layers

    if which == "last":
        idxs = [len(enc_layers) - 1]
    elif which == "all":
        idxs = list(range(len(enc_layers)))
    else:
        raise ValueError(which)

    for i in idxs:
        old = enc_layers[i].self_attn
        if CLIPAttention is None or not isinstance(old, CLIPAttention):
            print(f"[WARN] layer {i} self_attn type is {type(old)} (not CLIPAttention). skip.")
            continue

        new = CLIPAttentionCSA(vision_tower.config)
        new.load_state_dict(old.state_dict(), strict=True)

        dev = old.q_proj.weight.device
        dt = old.q_proj.weight.dtype
        new = new.to(device=dev, dtype=dt)

        enc_layers[i].self_attn = new
        print(f"[OK] Injected CSA into layer {i}: {type(old)} -> {type(new)}")

from transformers.models.clip.modeling_clip import CLIPAttention
import torch.nn.functional as F
class CLIPAttentionCSA(CLIPAttention):
    def __init__(self, config):
        super().__init__(config)

    def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: torch.Tensor = None,
            causal_attention_mask: torch.Tensor = None,
            output_attentions: bool = False,
            ):

        num_heads = self.num_heads 
        bsz, tgt_len, embed_dim = hidden_states.size()
        head_dim = self.head_dim 
        scale = head_dim ** -0.5

        q = self.q_proj(hidden_states) 
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        q = q.view(bsz, tgt_len, num_heads, head_dim).transpose(1, 2) 
        k = k.view(bsz, tgt_len, num_heads, head_dim).transpose(1, 2)
        v = v.view(bsz, tgt_len, num_heads, head_dim).transpose(1, 2)

        q_attn = torch.matmul(q, q.transpose(-1, -2)) * scale
        k_attn = torch.matmul(k, k.transpose(-1, -2)) * scale

        if attention_mask is not None:
            q_attn = q_attn + attention_mask
            k_attn = k_attn + attention_mask
        if causal_attention_mask is not None:
            q_attn = q_attn + causal_attention_mask
            k_attn = k_attn + causal_attention_mask

        attn_weights = F.softmax(q_attn, dim=-1) + F.softmax(k_attn, dim=-1)

        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, tgt_len, embed_dim)
        attn_output = self.out_proj(attn_output)

        return (attn_output, attn_weights) if output_attentions else (attn_output, None)


class CLIPAttentionRecordCLS(CLIPAttention):
    def __init__(self, config):
        super().__init__(config)
        self.last_cls_attn = None  # (B, H, 576)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor = None,
        causal_attention_mask: torch.Tensor = None,
        output_attentions: bool = False, 
    ):
        bsz, tgt_len, embed_dim = hidden_states.size()
        num_heads = self.num_heads
        head_dim = self.head_dim
        scale = head_dim ** -0.5

        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        q = q.view(bsz, tgt_len, num_heads, head_dim).transpose(1, 2)  # (B,H,T,D)
        k = k.view(bsz, tgt_len, num_heads, head_dim).transpose(1, 2)
        v = v.view(bsz, tgt_len, num_heads, head_dim).transpose(1, 2)

        attn_mask = None
        if attention_mask is not None:
            attn_mask = attention_mask
        if causal_attention_mask is not None:
            attn_mask = causal_attention_mask if attn_mask is None else (attn_mask + causal_attention_mask)

        attn_output = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,  
            dropout_p=0.0,
            is_causal=False
        )  # (B,H,T,D)

        attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, tgt_len, embed_dim)
        attn_output = self.out_proj(attn_output)

        scores_cls = torch.matmul(q[:, :, 0:1, :], k.transpose(-1, -2)) * scale

        if attention_mask is not None:
            scores_cls = scores_cls + attention_mask[:, :, 0:1, :]
        if causal_attention_mask is not None:
            scores_cls = scores_cls + causal_attention_mask[:, :, 0:1, :]

        probs_cls = scores_cls.softmax(dim=-1)
        self.last_cls_attn = probs_cls[:, :, 0, 1:].contiguous() 

        return attn_output, None
