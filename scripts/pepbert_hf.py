"""PepBERT (dzjxzyd/PepBERT-*) wrapped so the PepBenchmark PLM code can fine-tune it.

The encoder code is PepBERT's own model.py; only the pooling and the classification head are added here.
Head = the one HF uses for ESM2 (dense -> tanh -> linear, no dropout), so both models get the same kind of head.
"""
import importlib.util
import json
import re
from pathlib import Path

import torch
import torch.nn as nn
from tokenizers import Tokenizer, normalizers
from tokenizers.processors import TemplateProcessing
from transformers import PretrainedConfig, PreTrainedModel, PreTrainedTokenizerFast
from transformers.modeling_outputs import BaseModelOutput, SequenceClassifierOutput

WEIGHTS = Path("/workspace/pepbert_eval/weights")
PAD, SOS, EOS = 1, 2, 3


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def load_core(repo):
    """PepBERT encoder with its published weights (repo = e.g. PepBERT-large-UniParc)."""
    d = WEIGHTS / repo
    mod = _module(d / "model.py", "pepbert_model")
    cfg = _module(d / "config.py", "pepbert_config").get_config()
    vocab = len(json.loads((d / "tokenizer.json").read_text())["model"]["vocab"])
    core = mod.build_transformer(src_vocab_size=vocab, src_seq_len=cfg["seq_len"], d_model=cfg["d_model"])
    pt = sorted(d.glob("tmodel_*.pt"))
    assert len(pt) == 1, pt
    state = torch.load(pt[0], map_location="cpu", weights_only=True)["model_state_dict"]
    core.load_state_dict(state, strict=True)
    return core, cfg, vocab


def load_tokenizer(repo):
    tok = Tokenizer.from_file(str(WEIGHTS / repo / "tokenizer.json"))
    # the interaction code feeds "A C D"; PepBERT has no space token
    tok.normalizer = normalizers.Replace(" ", "")
    tok.post_processor = TemplateProcessing(single="[SOS] $A [EOS]", special_tokens=[("[SOS]", SOS), ("[EOS]", EOS)])
    return PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]", bos_token="[SOS]", eos_token="[EOS]",
        mask_token="[MASK]", model_input_names=["input_ids", "attention_mask"],
    )


class PepBertConfig(PretrainedConfig):
    model_type = "pepbert"

    def __init__(self, repo="PepBERT-large-UniParc", pooling="mean", d_model=320, **kw):
        super().__init__(**kw)
        self.repo, self.pooling, self.d_model = repo, pooling, d_model


def encode(core, input_ids, attention_mask):
    return core.encode(input_ids, attention_mask[:, None, None, :])


def pool(hidden, input_ids, attention_mask, how):
    if how == "sos":
        return hidden[:, 0]
    # mean over residues, without [SOS]/[EOS]/[PAD]: the pooling in PepBERT's README
    m = (attention_mask.bool() & (input_ids != SOS) & (input_ids != EOS)).unsqueeze(-1).to(hidden.dtype)
    return (hidden * m).sum(1) / m.sum(1).clamp(min=1)


class PepBertForSequenceClassification(PreTrainedModel):
    config_class = PepBertConfig

    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.core, cfg, _ = load_core(config.repo)
        self.core.projection_layer = nn.Identity()  # masked-LM output layer, not used here
        self.dense = nn.Linear(cfg["d_model"], cfg["d_model"])
        self.out_proj = nn.Linear(cfg["d_model"], config.num_labels)
        for m in (self.dense, self.out_proj):  # same init as ESM2's head
            nn.init.normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)

    def forward(self, input_ids, attention_mask=None, labels=None):
        h = encode(self.core, input_ids, attention_mask)
        logits = self.out_proj(torch.tanh(self.dense(pool(h, input_ids, attention_mask, self.config.pooling))))
        loss = None
        if labels is not None:
            if self.config.problem_type == "regression":
                loss = nn.functional.mse_loss(logits.squeeze(-1), labels.float())
            else:
                loss = nn.functional.cross_entropy(logits, labels.long())
        return SequenceClassifierOutput(loss=loss, logits=logits)


class PepBertBackbone(nn.Module):
    """For the interaction code, which reads last_hidden_state[:, 0, :]."""

    def __init__(self, repo, pooling="mean"):
        super().__init__()
        self.core, _, _ = load_core(repo)
        self.core.projection_layer = nn.Identity()
        self.pooling = pooling

    def forward(self, input_ids=None, attention_mask=None, **_):
        h = encode(self.core, input_ids, attention_mask)
        return BaseModelOutput(last_hidden_state=pool(h, input_ids, attention_mask, self.pooling).unsqueeze(1))


def split_name(model_key):
    """'PepBERT-large-UniParc@sos' -> (repo, pooling)"""
    m = re.fullmatch(r"(PepBERT-(?:large|small)-\w+?)(?:@(mean|sos))?", model_key)
    return (m.group(1), m.group(2) or "mean") if m else (None, None)
