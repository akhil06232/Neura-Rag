from __future__ import annotations

import threading
from typing import Iterator

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TextIteratorStreamer,
)

from config import HF_TOKEN, LLM_MODEL, MAX_NEW_TOKENS, TEMPERATURE


_tokenizer = None
_model = None


def _quant_config() -> BitsAndBytesConfig:
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )


def load_llm():
    global _tokenizer, _model
    if _model is not None:
        return _tokenizer, _model

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for 4-bit NF4 inference.")

    _tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL, token=HF_TOKEN)
    if _tokenizer.pad_token_id is None:
        _tokenizer.pad_token_id = _tokenizer.eos_token_id

    _model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL,
        quantization_config=_quant_config(),
        device_map="auto",
        torch_dtype=torch.float16,
        token=HF_TOKEN,
    )
    _model.eval()
    return _tokenizer, _model


def format_prompt(question: str, context: str) -> str:
    system = (
        "You are a precise assistant. Answer ONLY from the provided context. "
        "If the answer is not in the context, say you don't know. Cite sources by filename."
    )
    user = f"Context:\n{context}\n\nQuestion: {question}"
    tok, _ = load_llm()
    messages = [
        {"role": "user", "content": f"{system}\n\n{user}"},
    ]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.inference_mode()
def generate(question: str, context: str) -> str:
    tok, model = load_llm()
    prompt = format_prompt(question, context)
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    out = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=TEMPERATURE,
        do_sample=TEMPERATURE > 0,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
    )
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return tok.decode(new_tokens, skip_special_tokens=True).strip()


def stream(question: str, context: str) -> Iterator[str]:
    tok, model = load_llm()
    prompt = format_prompt(question, context)
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    kwargs = dict(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=TEMPERATURE,
        do_sample=TEMPERATURE > 0,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
        streamer=streamer,
    )
    thread = threading.Thread(target=model.generate, kwargs=kwargs)
    thread.start()
    for token in streamer:
        yield token
    thread.join()
