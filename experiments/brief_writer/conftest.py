"""Shared fixtures of the brief-writer experiment tests."""

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast


@pytest.fixture(scope="module")
def tokenizer():
    """A byte-level tokenizer carrying Inkling's message and channel special tokens."""
    tokens = [
        "<|message_model|>",
        "<|content_thinking|>",
        "<|content_text|>",
        "<|end_message|>",
        "<|content_model_end_sampling|>",
        "<|endoftext|>",
        "<|message_user|>",
        "<|message_tool|>",
    ]
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(
        ["line one\n\nline two", "work"],
        trainer=trainers.BpeTrainer(
            special_tokens=tokens,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            vocab_size=280,
        ),
    )
    result = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token=tokens[4],
        pad_token=tokens[5],
        additional_special_tokens=tokens,
        model_max_length=100,
    )
    result.chat_template = "<|message_user|><|content_text|>{{messages[0].content}}<|end_message|>"
    return result
