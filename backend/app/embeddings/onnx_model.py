

import os
from functools import lru_cache

import numpy as np

EMBEDDING_DIM = 384
MAX_LENGTH = 256

MODEL_PATH = os.getenv("ONNX_MODEL_PATH", "/model/model.onnx")
TOKENIZER_PATH = os.getenv("ONNX_TOKENIZER_PATH", "/model/tokenizer.json")


@lru_cache(maxsize=1)
def get_tokenizer():
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(TOKENIZER_PATH)
    tokenizer.enable_truncation(max_length=MAX_LENGTH)
    tokenizer.enable_padding(
        pad_id=0,
        pad_token="[PAD]",
    )
    return tokenizer


@lru_cache(maxsize=1)
def get_session():
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    return ort.InferenceSession(
        MODEL_PATH,
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def embed_texts(
    texts: list[str],
    batch_size: int = 32,
) -> list[list[float]]:
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    if not texts:
        return []

    tokenizer = get_tokenizer()
    session = get_session()
    all_embeddings = []

    expected_inputs = {item.name for item in session.get_inputs()}
    required_inputs = {"input_ids", "attention_mask", "token_type_ids"}

    if not required_inputs.issubset(expected_inputs):
        raise ValueError(
            f"ONNX model inputs must include {sorted(required_inputs)}; "
            f"received {sorted(expected_inputs)}."
        )

    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        encoded = tokenizer.encode_batch(batch)

        inputs = {
            "input_ids": np.asarray(
                [item.ids for item in encoded],
                dtype=np.int64,
            ),
            "attention_mask": np.asarray(
                [item.attention_mask for item in encoded],
                dtype=np.int64,
            ),
            "token_type_ids": np.asarray(
                [item.type_ids for item in encoded],
                dtype=np.int64,
            ),
        }

        hidden = session.run(None, inputs)[0]
        mask = inputs["attention_mask"][..., None].astype(np.float32)

        embeddings = (
            (hidden * mask).sum(axis=1)
            / np.maximum(mask.sum(axis=1), 1e-9)
        )

        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / np.maximum(norms, 1e-12)

        if embeddings.shape[1] != EMBEDDING_DIM:
            raise ValueError(
                f"Expected {EMBEDDING_DIM}-dimensional embeddings, "
                f"received {embeddings.shape[1]}."
            )

        if not np.isfinite(embeddings).all():
            raise ValueError("ONNX inference produced non-finite values.")

        all_embeddings.extend(embeddings.tolist())

    return all_embeddings
