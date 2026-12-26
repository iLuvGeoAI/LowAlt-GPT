# -*- coding: utf-8 -*-
import os, json, math, argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import open_clip
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model
from accelerate import Accelerator
from PIL import Image


# ================================================================
# ================================================================
class Config:
    llm_path = "meta-llama/Meta-Llama-3-8B"
    clip_model = "EVA01_g_14"
    clip_pretrained = "merged_eva01_g_14_clip_p14_f8395_t239862_laion2b_s13b_b90k"
    vis_dim = 1408
    llm_dim = 4096
    num_heads = 16
    sparse_temp = 1.0
    sparse_bias = 8.0
    max_txt_len = 256
    weight_decay = 0.01
    warmup_ratio = 0.05
    lora_r = 32
    lora_alpha = 64
    lora_dropout = 0.05
    stage1 = dict(lr=1e-3, epochs=5, batch_size=64)
    stage2 = dict(lr=2e-5, epochs=10, batch_size=32)


# ================================================================
# ================================================================
class LowAltTuning(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.q_proj = nn.Linear(cfg.vis_dim, cfg.vis_dim)
        self.k_proj = nn.Linear(cfg.vis_dim, cfg.vis_dim)
        self.v_proj = nn.Linear(cfg.vis_dim, cfg.vis_dim)
        self.kappa_mlp = nn.Sequential(
            nn.Linear(cfg.vis_dim, 256), nn.GELU(), nn.Linear(256, 1), nn.Sigmoid()
        )
        self.gate_alpha = nn.Linear(cfg.vis_dim * 2, cfg.vis_dim * 2, bias=False)
        self.gate_beta = nn.Parameter(torch.zeros(cfg.vis_dim * 2))
        self.proj = nn.Linear(cfg.vis_dim, cfg.llm_dim)

    def _attn(self, e, sim, global_attn):
        H, hd = self.cfg.num_heads, self.cfg.vis_dim // self.cfg.num_heads
        if global_attn:
            return F.softmax(sim, dim=-1) @ e
        B, N = sim.shape[0], sim.shape[-1]
        sim32 = sim.float()
        ratio = self.kappa_mlp(e.mean(dim=1)).squeeze(-1).clamp(1e-3, 1 - 1e-3)  # [B]
        outs = []
        for b in range(B):
            kth = torch.quantile(sim32[b], ratio[b].item(), dim=-1, keepdim=True)
            soft = torch.sigmoid((sim32[b] - kth) / self.cfg.sparse_temp)
            outs.append(sim32[b] + (soft - 1.0) * self.cfg.sparse_bias)
        sim_eff = torch.stack(outs).to(sim.dtype)
        return F.softmax(sim_eff, dim=-1) @ e

    def forward(self, e_vis):
        cfg = self.cfg
        B, N, D = e_vis.shape
        H, hd = cfg.num_heads, cfg.vis_dim // cfg.num_heads
        q = self.q_proj(e_vis).view(B, N, H, hd).transpose(1, 2)
        k = self.k_proj(e_vis).view(B, N, H, hd).transpose(1, 2)
        v = self.v_proj(e_vis).view(B, N, H, hd).transpose(1, 2)
        sim = (q @ k.transpose(-2, -1)) / math.sqrt(hd)

        e_sa = self._attn(v, sim, global_attn=True)
        e_ssa = self._attn(v, sim, global_attn=False)
        e_sa = e_sa.transpose(1, 2).reshape(B, N, D)
        e_ssa = e_ssa.transpose(1, 2).reshape(B, N, D)

        w = torch.sigmoid(self.gate_alpha(torch.cat([e_sa, e_ssa], -1)) + self.gate_beta)
        w_sa, w_ssa = w.chunk(2, dim=-1)
        w = torch.softmax(torch.stack([w_sa, w_ssa], dim=0), dim=0)
        e_fusion = w[0] * e_sa + w[1] * e_ssa
        return self.proj(e_fusion)


# ================================================================
# lora
# ================================================================
class LoRALinear(nn.Module):
    def __init__(self, linear, r, alpha, dropout):
        super().__init__()
        self.linear = linear
        self.linear.weight.requires_grad_(False)
        self.lora_A = nn.Parameter(torch.randn(r, linear.in_features) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(linear.out_features, r))
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.linear(x) + self.drop(x) @ self.lora_A.T @ self.lora_B.T * self.scale


def inject_lora_vision(trunk, cfg):
    n = 0
    for block in trunk.blocks:
        for name, mod in block.named_children():
            if isinstance(mod, nn.Linear) and name in ("qkv", "fc1", "fc2"):
                setattr(block, name, LoRALinear(mod, cfg.lora_r, cfg.lora_alpha, cfg.lora_dropout))
                n += 1
    return n


# ================================================================
#model
# ================================================================
class LowAltGPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        clip, _, preprocess = open_clip.create_model_and_transforms(
            cfg.clip_model, pretrained=cfg.clip_pretrained
        )
        self.vision_encoder = clip.visual
        self.preprocess = preprocess
        self.alignment = LowAltTuning(cfg)
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.llm_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        self.llm = AutoModelForCausalLM.from_pretrained(
            cfg.llm_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        self.llm.config.use_cache = False

    def encode_vision(self, pixel_values):
        trunk = self.vision_encoder.trunk
        feats = trunk.forward_features(pixel_values)
        if feats.shape[1] == 257:
            feats = feats[:, 1:, :]
        feats = trunk.norm(feats)
        return feats

    def forward(self, pixel_values, input_ids, attention_mask, labels=None):
        e_aligned = self.alignment(self.encode_vision(pixel_values)).to(self.llm.dtype)
        text_embeds = self.llm.get_input_embeddings()(input_ids)
        inputs_embeds = torch.cat([e_aligned, text_embeds], dim=1)
        vis_len = e_aligned.shape[1]
        vis_mask = torch.ones(
            (attention_mask.shape[0], vis_len),
            dtype=attention_mask.dtype, device=attention_mask.device,
        )
        full_mask = torch.cat([vis_mask, attention_mask], dim=1)
        full_labels = None
        if labels is not None:
            vis_labels = torch.full_like(vis_mask, -100)
            full_labels = torch.cat([vis_labels, labels], dim=1)
        return self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=full_mask,
            labels=full_labels,
        )

    @torch.no_grad()
    def generate(self, pixel_values, prompt, max_new_tokens=128):
        self.eval()
        device = next(self.llm.parameters()).device
        img = self.preprocess(Image.open(prompt.pop("image")).convert("RGB")).unsqueeze(0).to(device)
        e = self.alignment(self.encode_vision(img)).to(self.llm.dtype)
        ids = self.tokenizer(prompt["instruction"], return_tensors="pt").input_ids.to(device)
        emb = torch.cat([e, self.llm.get_input_embeddings()(ids)], dim=1)
        out = self.llm.generate(inputs_embeds=emb, max_new_tokens=max_new_tokens, do_sample=False)
        return self.tokenizer.decode(out[0], skip_special_tokens=True)


# ================================================================
# align
# instruct
# ================================================================
def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


class AlignDataset(Dataset):
    def __init__(self, rows, model, tokenizer, max_len):
        self.rows, self.model, self.tok, self.max_len = rows, model, tokenizer, max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        img = self.model.preprocess(Image.open(r["image"]).convert("RGB"))
        enc = self.tok(r["caption"], truncation=True, max_length=self.max_len,
                       padding="max_length", return_tensors="pt")
        labels = enc.input_ids.squeeze(0).clone()
        labels[labels == self.tok.pad_token_id] = -100
        return img, enc.input_ids.squeeze(0), enc.attention_mask.squeeze(0), labels


class InstructDataset(Dataset):
    def __init__(self, rows, model, tokenizer, max_len):
        self.rows, self.model, self.tok, self.max_len = rows, model, tokenizer, max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        img = self.model.preprocess(Image.open(r["image"]).convert("RGB"))
        p_ids = self.tok(r["instruction"], add_special_tokens=False,
                         truncation=True, max_length=self.max_len // 2).input_ids
        a_ids = self.tok(r["answer"] + self.tok.eos_token, add_special_tokens=False,
                         truncation=True, max_length=self.max_len // 2).input_ids
        input_ids = torch.tensor(p_ids + a_ids[: self.max_len - len(p_ids)])
        attn = torch.ones_like(input_ids)
        pad = self.max_len - input_ids.shape[0]
        input_ids = F.pad(input_ids, (0, pad), value=self.tok.pad_token_id)
        attn = F.pad(attn, (0, pad), value=0)
        labels = input_ids.clone()
        labels[: len(p_ids)] = -100
        labels[labels == self.tok.pad_token_id] = -100
        return img, input_ids, attn, labels

# train
# ================================================================
def train_stage(model, rows, stage, args, accelerator):
    cfg = model.cfg
    hp = cfg.stage1 if stage == 1 else cfg.stage2

    if stage == 1:
        for p in model.vision_encoder.parameters():
            p.requires_grad_(False)
        for p in model.llm.parameters():
            p.requires_grad_(False)
        for p in model.alignment.parameters():
            p.requires_grad_(True)
        params = [p for p in model.parameters() if p.requires_grad]
    else:
        model.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        n_vis = inject_lora_vision(model.vision_encoder.trunk, cfg)
        print(f"vision LoRA injected: {n_vis} layers")
        llm_lora = LoraConfig(
            r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
            bias="none", task_type="CAUSAL_LM",
        )
        model.llm = get_peft_model(model.llm, llm_lora)
        for p in model.alignment.parameters():
            p.requires_grad_(True)
        params = [p for p in model.parameters() if p.requires_grad]
        print(f"trainable params: {sum(p.numel() for p in params)/1e6:.1f}M")

    ds_cls = AlignDataset if stage == 1 else InstructDataset
    ds = ds_cls(rows, model, model.tokenizer, cfg.max_txt_len)
    loader = DataLoader(ds, batch_size=hp["batch_size"], shuffle=True,
                        num_workers=args.workers, pin_memory=True, drop_last=True)
    loader = accelerator.prepare(loader)

    optimizer = torch.optim.AdamW(params, lr=hp["lr"], weight_decay=cfg.weight_decay)
    total_steps = math.ceil(len(loader) / args.accum) * hp["epochs"]
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, int(cfg.warmup_ratio * total_steps), total_steps
    )
    optimizer, scheduler = accelerator.prepare(optimizer, scheduler)

    for epoch in range(hp["epochs"]):
        model.train()
        total = 0.0
        for step, batch in enumerate(loader):
            with accelerator.accumulate(model):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(*batch)
                accelerator.backward(out.loss)
                accelerator.clip_grad_norm_(params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            total += out.loss.item()
            if (step + 1) % 50 == 0 and accelerator.is_main_process:
                print(f"[Stage {stage}] ep{epoch+1}/{hp['epochs']} step{step+1}/{len(loader)} "
                      f"loss={total/(step+1):.4f} lr={scheduler.get_last_lr()[0]:.2e}")

        if accelerator.is_main_process:
            out_dir = os.path.join(args.output_dir, f"stage{stage}_epoch{epoch+1}")
            os.makedirs(out_dir, exist_ok=True)
            unwrapped = accelerator.unwrap_model(model)
            torch.save(unwrapped.alignment.state_dict(), os.path.join(out_dir, "alignment.pth"))
            unwrapped.vision_encoder.trunk.save_pretrained(
                os.path.join(out_dir, "vision_lora")) if stage == 2 else None
            if stage == 2:
                unwrapped.llm.save_pretrained(os.path.join(out_dir, "llm_lora"))
            print(f"saved -> {out_dir}")


# ================================================================
# ================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--align_data", default="lowalt_dataset_align.jsonl")
    ap.add_argument("--instruct_data", default="lowalt_dataset_instruct.jsonl")
    ap.add_argument("--output_dir", default="./checkpoints")
    ap.add_argument("--stages", default="1,2")
    ap.add_argument("--accum", type=int, default=2, help="Stage 1")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--resume_alignment", default=None, help="Stage 2")
    args = ap.parse_args()

    accelerator = Accelerator(mixed_precision="bf16", gradient_accumulation_steps=args.accum)
    cfg = Config()
    model = LowAltGPT(cfg)

    if args.resume_alignment:
        sd = torch.load(args.resume_alignment, map_location="cpu")
        model.alignment.load_state_dict(sd)
        print(f"loaded alignment from {args.resume_alignment}")

    model = accelerator.prepare(model)

    stages = [int(s) for s in args.stages.split(",")]
    for stage in stages:
        rows = load_jsonl(args.align_data if stage == 1 else args.instruct_data)
        print(f"Stage {stage}: {len(rows)} samples")
        train_stage(model, rows, stage, args, accelerator)


if __name__ == "__main__":
    main()
