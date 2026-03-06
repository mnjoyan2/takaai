import transformers
from absl import logging

from tts.core import constants
from tts.data import caching

_NUM_SPECIAL_SPEECH_TOKENS = 8


def build_tokenizer(
    model_name: str, max_seq_len: int, codebook_size: int, is_lora: bool
) -> transformers.AutoTokenizer:
    """Creates a tokenizer for the model."""
    cache_dir = caching.get_hf_cache_dir()
    logging.info(
        "Loading tokenizer using the following HF cache directory: [%s]...", cache_dir
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_name,
        model_max_length=max_seq_len,
        padding_side="right",
        cache_dir=cache_dir,
    )
    tokenizer.pad_token = tokenizer.eos_token
    original_vocab_size = len(tokenizer)
    logging.info(
        "Loaded [%s] tokenizer with [%d] tokens.", model_name, original_vocab_size
    )

    new_tokens = [
        constants.SPEECH_START_TOKEN,
        constants.SPEECH_END_TOKEN,
        constants.TEXT_PROMPT_START_TOKEN,
        constants.TEXT_PROMPT_END_TOKEN,
        constants.VOICE_DESCRIPTION_START_TOKEN,
        constants.VOICE_DESCRIPTION_END_TOKEN,
        constants.SOUND_EFFECT_START_TOKEN,
        constants.SOUND_EFFECT_END_TOKEN,
    ]
    new_tokens.extend(
        [constants.SPEECH_TOKEN_PATTERN.format(i) for i in range(codebook_size)]
    )
    num_added_tokens = tokenizer.add_tokens(sorted(new_tokens))
    new_vocab_size = len(tokenizer)

    logging.info(
        "Added [%d] speech tokens to the tokenizer total. Final vocab size: [%d].",
        num_added_tokens,
        new_vocab_size,
    )

    return tokenizer
