"""Semantic chunking: cut where the meaning changes, not where the markup does.

Two methods, both starting from embedded sentences and neither bounded in size:
a chunk is as long as its subject lasts.

`semantic` is the breakpoint method. Each sentence is embedded with its
neighbours and a boundary is placed wherever the similarity between consecutive
groups drops far enough -- `breakpoint_percentile` says how far, as a percentile
of the drops seen in that document. It is a local decision: each gap is judged
on its own. LlamaIndex's SemanticSplitterNodeParser implements it.

`clustered` decides globally instead. Agglomerative clustering merges the most
similar pair of groups repeatedly, but under a connectivity constraint that only
lets a group merge with the one beside it, so a cluster is always a contiguous
run of sentences and the document keeps its order. The constraint is what makes
clustering usable for chunking at all: unconstrained, it would gather every
mention of a subject scattered through the document into one cluster, which is
not a passage anyone can retrieve.

The embedding model is injected rather than fixed in both, because it is the
expensive part and the one a result depends on most: the same document chunked
with two encoders is two different experiments.

Embeddings come from an OpenAI-compatible endpoint. `openai_embedding` reads the
usual environment (OPENAI_API_KEY, OPENAI_API_BASE) and takes a `proxy`, since
the endpoint is not always reachable directly.

Every sentence of a document is embedded, and a sweep embeds them all again:
three `breakpoint_percentile` values over one dataset send the same sentence
windows three times, though only the cut that follows differs. So
`openai_embedding` takes a `cache`, a directory where each text's vector is
kept, in one SQLite file per model, keyed by the text's hash. A text met before
-- in another run of the sweep, a run started again, or a window `tiled` or
`clustered` shares with `semantic` -- is read back instead of sent. SQLite
rather than a JSON file because the cache grows a request at a time and a run
stopped halfway must keep what it paid for without a resume step of its own.
"""

import os
import re
import sqlite3
import time
from hashlib import sha256
from pathlib import Path

import numpy as np

from dotenv import load_dotenv
from llama_index.core.bridge.pydantic import PrivateAttr
from llama_index.core.node_parser import SemanticSplitterNodeParser
from llama_index.embeddings.openai_like import OpenAILikeEmbedding
from openai import DefaultHttpxClient
from scipy.sparse import diags
from sklearn.cluster import AgglomerativeClustering

from ..llm import count_cached, count_usage, usage, usage_since

from .base import split_spans, to_chunks
from .segment import sentence_pieces, sentence_spans

load_dotenv(override=True)

# SQLite allows at most 999 parameters in one statement in older builds.
_LOOKUP_SIZE = 500


def _open_cache(directory, model):
    """Open, creating it if need be, the cache file of `model` in `directory`."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{re.sub(r'[^\w.-]', '_', model)}.sqlite"
    connection = sqlite3.connect(path, check_same_thread=False)
    connection.execute("CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, "
                       "vector BLOB NOT NULL, tokens REAL NOT NULL, seconds REAL NOT NULL)")
    return connection


def _as_vector(blob):
    return np.frombuffer(blob, dtype=np.float32).astype(float).tolist()


class _CachedEmbedding(OpenAILikeEmbedding):
    """OpenAILikeEmbedding that reads vectors from a cache and adds the ones it sends for.

    A subclass because LlamaIndex's SemanticSplitterNodeParser takes an
    embedding model, not a function; `_get_text_embeddings` is the one method
    every batch of every chunker here goes through.
    """

    _cache: sqlite3.Connection = PrivateAttr()

    def _get_text_embeddings(self, texts):
        keys = [sha256(text.encode("utf-8")).hexdigest() for text in texts]
        found = {}
        unique = list(dict.fromkeys(keys))
        for start in range(0, len(unique), _LOOKUP_SIZE):
            part = unique[start:start + _LOOKUP_SIZE]
            rows = self._cache.execute(
                f"SELECT key, vector, tokens, seconds FROM embeddings WHERE key IN "
                f"({', '.join('?' * len(part))})", part)
            found.update({key: row for key, *row in rows})
        hits = [key for key in keys if key in found]
        if hits:
            count_cached("embedding", len(hits), sum(found[key][1] for key in hits),
                         sum(found[key][2] for key in hits))

        missing = {key: text for key, text in zip(keys, texts) if key not in found}
        if missing:
            before, started = usage(thread=True), time.perf_counter()
            vectors = super()._get_text_embeddings(list(missing.values()))
            seconds = time.perf_counter() - started
            # The endpoint reports one total per request, and the request takes
            # one time; each text is given a share of both by length, which is
            # exact again summed over a request.
            tokens = usage_since(before, thread=True).get("embedding_tokens", 0)
            characters = sum(len(text) for text in missing.values()) or 1
            rows = [(key, np.asarray(vector, dtype=np.float32).tobytes(),
                     tokens * len(text) / characters, seconds * len(text) / characters)
                    for (key, text), vector in zip(missing.items(), vectors)]
            with self._cache:
                self._cache.executemany("INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?, ?)",
                                        rows)
            found.update({key: row for key, *row in rows})
        # Sent or not, every vector comes back through float32, as stored, so a
        # run reading from the cache cuts exactly where the first one did.
        return [_as_vector(found[key][0]) for key in keys]


def openai_embedding(model, api_key=None, api_base=None,
                     proxy=None, batch_size=64, timeout=60.0, cache=None, **kwargs):
    """Build an embedding client for any OpenAI-compatible endpoint.

    OpenAILikeEmbedding is used rather than OpenAIEmbedding because the latter
    validates the model name against an enum of OpenAI's own models and refuses
    anything else. `model` is the name the endpoint serves the encoder under.
    Choose a multilingual one for these corpora: PoQuAD is Polish, and an
    English-only encoder would put its breakpoints in the wrong places. The
    experiments here use bge-m3.

    `batch_size` is how many sentences go up per request. 64 is the largest the
    endpoint used here accepts -- it answers 413 rather than splitting the batch
    itself -- and a safe value elsewhere; raise it where the endpoint allows.

    `api_key` and `api_base` default to OPENAI_API_KEY and OPENAI_API_BASE.
    `proxy` is an http(s) proxy URL; it is applied by handing the client its own
    httpx client, which is the only way through to the underlying SDK.
    `cache` is a directory to keep vectors in and read them back from (see the
    module docstring), each with the tokens and seconds it cost when it was
    sent; what the cache answers is counted by `llm.usage` at that cost (see
    `llm.count_cached`). Anything else -- `dimensions`,
    `max_retries` -- passes straight through.
    """
    # Its own HTTP client, so that its calls are counted with every other's
    # (see `llm.count_usage`).
    options = {"proxy": proxy, "timeout": timeout} if proxy else {}
    client = DefaultHttpxClient(event_hooks={"response": [count_usage]}, **options)
    embedding = (_CachedEmbedding if cache else OpenAILikeEmbedding)(
        model_name=model,
        api_key=api_key or os.environ.get("OPENAI_API_KEY"),
        api_base=api_base or os.environ.get("OPENAI_API_BASE"),
        embed_batch_size=batch_size,
        timeout=timeout,
        http_client=client,
        **kwargs,
    )
    if cache:
        embedding._cache = _open_cache(cache, model)
    return embedding


def semantic(document, embed_model, breakpoint_percentile=95, buffer_size=1,
             language="auto", doc_id=""):
    """Chunk `document` where consecutive sentences stop resembling each other.

    `breakpoint_percentile` is the cut threshold: 95 breaks at the largest 5% of
    similarity drops, so a lower number means more, smaller chunks.
    `buffer_size` is how many neighbouring sentences are embedded together --
    1 compares single sentences, which is noisier than grouping them.

    `embed_model` is a LlamaIndex embedding model, such as one built by
    `openai_embedding`; every sentence of the document is sent to it. `language` is a pysbd code, used
    for the sentence segmentation the method starts from.
    """
    parser = SemanticSplitterNodeParser(
        embed_model=embed_model,
        breakpoint_percentile_threshold=breakpoint_percentile,
        buffer_size=buffer_size,
        sentence_splitter=sentence_pieces(language),
    )
    return to_chunks(document, split_spans(document, parser), doc_id)


def _window(document, sentences, position, buffer):
    """Text of the sentence at `position` plus its `buffer` neighbours each side."""
    first_sentence = max(0, position - buffer)
    last_sentence = min(len(sentences) - 1, position + buffer)
    return document[sentences[first_sentence][0]:sentences[last_sentence][1]]


def clustered(document, embed_model, percentile=95, threshold=None, buffer=1,
              language="auto", doc_id=""):
    """Chunk `document` by clustering its sentences, adjacent ones only.

    Each sentence is embedded together with its `buffer` neighbours on either
    side, so a short line is judged in context rather than on its own; the chunk
    boundaries still fall between sentences.

    Clustering merges the closest pair of neighbouring groups over and over, and
    stops merging at the distance cut (sklearn's `distance_threshold`): each
    cluster left is one chunk. A chunk is therefore as long as its subject
    lasts, with no token budget.

    The cut is `percentile` of the distances between neighbouring sentences in
    this document -- 95 keeps only the outlying gaps as boundaries, which is
    what marks a real change of subject. `threshold` fixes that distance
    absolutely instead, but it is not portable: bge-m3 puts neighbours 0.47
    apart on average, so the usable band is narrow and moves with the encoder.
    """
    sentences = sentence_spans(document, language)
    sentence_count = len(sentences)
    if sentence_count < 2:
        return to_chunks(document, sentences, doc_id)

    sentence_vectors = np.array(embed_model.get_text_embedding_batch(
        [_window(document, sentences, position, buffer) for position in range(sentence_count)]))

    if threshold is None:
        unit_vectors = sentence_vectors / np.linalg.norm(sentence_vectors, axis=1, keepdims=True)
        neighbour_distances = 1 - np.sum(unit_vectors[:-1] * unit_vectors[1:], axis=1)
        threshold = float(np.percentile(neighbour_distances, percentile))

    # The connectivity graph is the chain 0-1-2-...-n: a group may only ever
    # merge with the one beside it, so every cluster is a contiguous run of
    # sentences and the document keeps its order.
    neighbour_graph = diags([np.ones(sentence_count - 1), np.ones(sentence_count - 1)],
                            offsets=[-1, 1], format="csr")
    labels = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=threshold,
        metric="cosine",
        linkage="average",
        connectivity=neighbour_graph,
    ).fit(sentence_vectors).labels_

    # Clusters are contiguous, so a chunk ends wherever the label changes.
    spans, first = [], 0
    for position in range(1, sentence_count + 1):
        if position == sentence_count or labels[position] != labels[first]:
            spans.append((sentences[first][0], sentences[position - 1][1]))
            first = position
    return to_chunks(document, spans, doc_id)


def _blocks(document, sentences, block):
    """Text of the run of `block` sentences starting at each position.

    One list serves both sides of every comparison: the block starting at
    position s is the *following* block for s, and the *preceding* block for
    s + block. So a document costs one embedding per sentence, not two.
    """
    count = len(sentences)
    return [document[sentences[start][0]:sentences[min(count - 1, start + block - 1)][1]]
            for start in range(count)]


def tiled(document, embed_model, block=3, percentile=90, neighbourhood=2,
          language="auto", doc_id=""):
    """Chunk `document` where a block of sentences stops resembling the next block.

    Rather than comparing one sentence with the next, each candidate boundary is
    judged by what surrounds it: the `block` sentences before it, against the
    `block` sentences from it onwards. A single odd sentence therefore cannot
    open a chunk on its own -- it has to change what follows it -- which is the
    weakness of the consecutive-sentence comparison in `semantic`.

    A position becomes a boundary when its dissimilarity clears the `percentile`
    of all the dissimilarities in the document *and* is the largest within
    `neighbourhood` positions either side. The threshold alone would mark every
    position across a long transition; the local maximum alone would mark the
    best position in every flat stretch, however unremarkable. Set
    `neighbourhood` to 0 to keep only the threshold.

    This is the shape of Hearst's TextTiling, with embeddings in place of its
    word-overlap score.

    A block is a number of sentences, not a number of tokens, although equal
    token lengths would be the fairer comparison: three bullet points are a
    quarter the length of three prose sentences, and the dissimilarity spikes
    where a list begins for that reason alone. Equalising by tokens was tried
    and does remove those spikes -- on gov.uk pages it lifted the share of
    boundaries landing on a real heading from 43% to 60% -- but it reads worse
    on prose (Qasper 22% against 27%), costs two embeddings per position instead
    of one, since neither side's text is reusable, and widens the run of
    positions at each end that cannot be judged at all.
    """
    sentences = sentence_spans(document, language)
    count = len(sentences)
    # Every comparison needs a full block on each side, so a document shorter
    # than two blocks has no position that can be judged at all.
    if count <= 2 * block:
        return to_chunks(document, [(sentences[0][0], sentences[-1][1])] if sentences else [], doc_id)

    block_vectors = np.array(embed_model.get_text_embedding_batch(
        _blocks(document, sentences, block)))
    block_vectors /= np.linalg.norm(block_vectors, axis=1, keepdims=True)

    # A candidate at position s compares sentences [s-block, s-1] with
    # [s, s+block-1]. Positions past count-block are left out: their following
    # block would be truncated, which inflates the dissimilarity for a reason
    # that has nothing to do with the text.
    candidates = list(range(block, count - block + 1))
    dissimilarity = {position: 1 - float(block_vectors[position - block] @ block_vectors[position])
                     for position in candidates}

    threshold = float(np.percentile(list(dissimilarity.values()), percentile))
    boundaries = []
    for position in candidates:
        if dissimilarity[position] < threshold:
            continue
        nearby = [dissimilarity[other] for other in candidates
                  if abs(other - position) <= neighbourhood]
        if dissimilarity[position] >= max(nearby):
            boundaries.append(position)

    spans, start = [], 0
    for boundary in boundaries + [count]:
        if boundary > start:
            spans.append((sentences[start][0], sentences[boundary - 1][1]))
            start = boundary
    return to_chunks(document, spans, doc_id)
