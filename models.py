"""Pinned pretrained model loading. Torch is imported only for neural modes."""
DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DENSE_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
DENSE_DIMENSION = 384
DENSE_MAX_LENGTH = 256
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
RERANK_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
RERANK_MAX_LENGTH = 512


def load_encoder(device="cpu"):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        DENSE_MODEL, revision=DENSE_REVISION, backend="torch", device=device,
        model_kwargs={"use_safetensors": True},
    )
    if (model.max_seq_length != DENSE_MAX_LENGTH
            or model.get_sentence_embedding_dimension() != DENSE_DIMENSION):
        raise ValueError("Unexpected embedding model dimension or maximum length")
    return model


def load_reranker(device="cpu"):
    from sentence_transformers import CrossEncoder

    return CrossEncoder(
        RERANK_MODEL, revision=RERANK_REVISION, backend="torch", device=device,
        max_length=RERANK_MAX_LENGTH, model_kwargs={"use_safetensors": True},
    )


def embed(model, texts, batch_size=32):
    import numpy as np

    return np.ascontiguousarray(model.encode(
        texts, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True,
        precision="float32", show_progress_bar=False,
    ), dtype=np.float32)


def configure_threads(threads):
    import os

    # Set these before neural/NumPy imports where possible.
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import faiss
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(threads)
    faiss.omp_set_num_threads(threads)
    threadpool_limits(limits=threads, user_api="blas")


def synchronize(device):
    if device.startswith("cuda"):
        import torch

        torch.cuda.synchronize(device)
