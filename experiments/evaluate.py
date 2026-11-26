"""Evaluation: how well the rankings of a retrieval or reranking run find each question's evidence.

    .venv\\Scripts\\python.exe -m experiments.evaluate experiments/configs/evaluate.json

The configuration file names the runs to score, and optionally a RAGAS judge:

    {
      "results": "squad/**",
      "max_items": 300,
      "ragas": {"judge_model": "gpt-oss-120b", "k": 5, "max_items": 200,
                "metrics": ["context_relevance"], "requests_per_minute": 10,
                "workers": 8}
    }

`results` is a path under `results/` written by `retrieve.py` or `rerank.py`,
a glob pattern over such paths, "all", or a list of them. Each run is scored
on the first `max_items` questions of the sample order (`common.sample_order`)
that its `ranking.jsonl` holds, or on every one when `max_items` is left out,
so a long run can be scored on the sample a shorter one has; the summary
records `max_items`. Everything goes into the run's own directory:

    <run>/evaluation/summary.json                  holds the span metrics and the RAGAS ones.
    <run>/evaluation/ragas-<judge>-k=<k>.jsonl     holds the judge's verdict on each question.

The span metrics (`rag.evaluation`) call no model and are recomputed from the
rankings at every run. Unanswerable questions are not scored (`common.load_items`
leaves them out), including those a run ranked before they were. In a
dataset with evidence spans, a question without spans in the index's rendering
is left out too, after the sample is drawn (`skipped["no_evidence"]` counts
them), so that every metric of a run is a mean over the same questions: on
Qasper, the few its annotators answered without marking a passage. A dataset
with no spans at all -- LiteraryQA and TriviaQA, whose loaders record none --
keeps every question and gets only `doc_hit`.

Evidence recall is also given at a context budget (`evidence_recall@<n>tok`,
`rag.evaluation.BUDGETS`): the ranking is read until n tokens of document
text, each chunk counted by its own text alone (tags stripped for HTML; no
augmentation, no label) in cl100k_base, the chunkers' tokenizer. The judge at
a budget is shown the same chunks with their augmentations and labels. It compares chunkings at
equal context, where recall@k favours the largest chunks. A ranking too short to
fill the budget is scored on what it holds; `budget_filled@<n>tok` is the share
of questions it filled, so read the recall at n only where that is near 1. A
`top_k=50` ranking fills 4,096 tokens only if its chunks average more than 82
tokens (4,096 / 50), which Markdown's on ConditionalQA do not; the chunking
comparison was retrieved again at `top_k=100` for that reason.

A dataset's evidence is not all alike, which the per-dataset tables should
note. SQuAD's one span is the paragraph the question was written against, not
the answer inside it. Qasper's merge the evidence of several annotators, each
enough alone, so `evidence_recall` there undercounts an answerable context. ConditionalQA's are
the page elements an answer and its conditions rest on together, which
`evidence_recall` measures and `hit` does not. TriviaQA's evidence is a whole
document, so it records no spans and gets `doc_hit` alone.
GutenQA's "chunk" matches (12%) are the gold chunk of the source dataset,
longer than the answer itself.

The summary also gives the mean `cost` of a question, from its line in
`ranking.jsonl`, and the medians of the seconds. A question ranked before costs
were recorded has none, and `questions` says how many do.

With `ragas`, the first `k` chunks (5) of each ranking -- or, with `budget`
in place of `k`, the first chunks that fit in that many tokens, cut as for
`evidence_recall@<n>tok` -- are judged by
`judge_model` (`rag.judge`) on `metrics`: `context_relevance` by default, two
calls a question; `context_precision` and `context_recall`, k + 1 calls, when
named. The sample is the first `ragas.max_items` (200) of the questions scored
that have a reference answer, which precision and recall need, so that every
metric is judged on the same questions. `workers` questions (8) are judged at once, their calls kept to the
judge's `requests_per_minute` at the endpoint (10 for gpt-oss-120b); left out,
they are not spaced. A chunk is shown to the judge as `build_text_for_llm`
gives it: each augmentation headed by its metadata key, then `original_text`
(tags stripped for HTML), so the judge can tell what the document says from
what was generated about it. Verdicts are appended a batch of questions at a
time, so a stopped run continues after the questions already judged; a
question whose judging failed is kept with its error and left out of the
means, and judged again the next time the run is evaluated. The judge and `k`
(or `budget`) name the file, `ragas-<judge>-k=5.jsonl` or
`ragas-<judge>-budget=2048.jsonl`, and the summary holds one entry per pair
under `ragas`, its metrics named `context_recall@5` or `context_recall@2048tok`.
At a budget, the chunking comparison judges context recall only: the number of
chunks judged, and so precision's calls and its average, vary with chunk size. Metrics
judged in separate passes share the file: a question is judged only on the
metrics it has no verdict for yet, and the entry gives every metric the file
holds. At about a minute a question for precision and recall under the judge's
limit, those two are meant for a few runs, not a grid.
"""

import asyncio
from statistics import mean, median

from llama_index.core.utils import get_tokenizer
from tqdm import tqdm

from rag.chunking.base import build_text_for_llm, plain_text
from rag.evaluation import mean_scores, relevant_chunks, score, within_budget

from experiments.common import (INDEXES, RERANK_DEPTH, RESULTS, RETRIEVAL_DEPTH, append_jsonl,
                                check_keys, index_chunks, load_chunks, load_config, load_items,
                                name, parse_arguments, read_json, read_jsonl, relative, resolve,
                                run_each, sample_order, write_json)

CONFIG_KEYS = ("results", "max_items", "ragas")
RAGAS_KEYS = ("judge_model", "k", "budget", "max_items", "metrics", "requests_per_minute", "workers")


def summarize_cost(records):
    """The mean cost of a question, and the median of its seconds, over the records that have one."""
    costs = [record["cost"] for record in records if "cost" in record]
    if not costs:
        return {}
    summary = {"questions": len(costs)}
    for key in sorted({key for cost in costs for key in cost}):
        values = [cost.get(key, 0) for cost in costs]
        summary[key] = round(mean(values), 6)
        if key.endswith("_seconds"):
            summary[key.replace("_seconds", "_seconds_median")] = round(median(values), 6)
    return summary


def _setup(directory):
    """A run's configuration, and the retrieval run's (its own, for a retrieval run)."""
    config = read_json(directory / "config.json")
    return config, (config["retrieval_config"] if config["stage"] == "rerank" else config)


def _scored(directory, items, max_items=None):
    """The run's rankings of `items`, in sample order, the first `max_items` of them.

    Returns them and the number of questions without spans left out. A run
    ranked before unanswerable questions were left out still holds them; they
    are not in `items`. Questions without spans are dropped from the sample
    only when the dataset has spans, and after it is drawn, so that the sample
    stays the questions the runs were ranked on.
    """
    records = sorted((record for record in read_jsonl(directory / "ranking.jsonl")
                      if record["id"] in items), key=lambda record: sample_order(record["id"]))
    records = records[:max_items]
    if not any(item["spans"] for item in items.values()):
        return records, 0
    kept = [record for record in records if items[record["id"]]["spans"]]
    return kept, len(records) - len(kept)


def token_counter(chunk_at):
    """A function giving a ranking entry's length in tokens, for the metrics at a token budget.

    `chunk_at` maps `(doc_id, index)` to the index's chunks. Only the chunk's own
    text counts (`plain_text`: `original_text`, tags stripped for HTML), not its
    augmentations nor the labels `build_text_for_llm` adds, so a budget is the
    same amount of document text for every chunking and augmentation. It is
    counted once, in the tokenizer the chunkers budget in.
    """
    tokenizer, counted = get_tokenizer(), {}

    def tokens(entry):
        key = (entry[0], entry[3])
        if key not in counted:
            chunk = chunk_at[key]
            counted[key] = len(tokenizer(plain_text(chunk.original_text, chunk.metadata)))
        return counted[key]

    return tokens


def score_spans(directory, max_items=None):
    """Score one run's rankings against the evidence spans; return the summary.

    Only the first `max_items` questions of the sample order are scored, or
    all of them when it is None.
    """
    config, retrieval = _setup(directory)
    chunks_config = retrieval["chunks_config"]
    chunks_by_document = {}
    for chunk in load_chunks(index_chunks(INDEXES / retrieval["index"])):
        chunks_by_document.setdefault(chunk.doc_id, []).append(chunk)
    items, skipped = load_items(chunks_config["dataset"], chunks_config["rendering"],
                                set(chunks_by_document))
    items = {item["id"]: item for item in items}
    records, skipped["no_evidence"] = _scored(directory, items, max_items)
    if not records:
        raise FileNotFoundError(f"{directory} holds no rankings yet")

    tokens = token_counter({(chunk.doc_id, chunk.index): chunk
                            for chunks in chunks_by_document.values() for chunk in chunks})
    scores = []
    for record in records:
        item = items[record["id"]]
        relevant = relevant_chunks([tuple(span) for span in item["spans"]], chunks_by_document)
        ranked = [tokens(entry) for entry in record["ranking"]] if item["spans"] else None
        scores.append(score(record["ranking"], item["spans"], item["documents"], relevant,
                            tokens=ranked))
    lengths = [chunk.end - chunk.start for chunks in chunks_by_document.values()
               for chunk in chunks]
    reranking = ({key: config[key] for key in ("method", "model", "top_k", "max_tokens")}
                 if config["stage"] == "rerank" else None)
    return {
        "dataset": chunks_config["dataset"],
        "run": relative(directory, RESULTS),
        "index": retrieval["index"],
        "setup": relative(directory, RESULTS / retrieval["index"]),
        "chunking": chunks_config,
        "embedding": retrieval["index_config"]["embedding"],
        "retrieval": {"method": retrieval["method"], "top_k": retrieval["top_k"]},
        "reranking": reranking,
        "documents": retrieval["documents"],
        "chunks": retrieval["chunks"],
        "mean_chunk_chars": sum(lengths) / len(lengths) if lengths else 0,
        "skipped": skipped,
        "max_items": max_items,
        "items": len(scores),
        "metrics": mean_scores(scores),
        "cost": summarize_cost(records),
    }


def judge_run(directory, judge_model, k=5, max_items=200, metrics=None,
              requests_per_minute=None, workers=8, scored=None, budget=None):
    """Judge one run's rankings with RAGAS, continuing what is on disk; return the summary entry.

    The sample is the first `max_items` questions with a reference answer
    among the first `scored` of the sample order (all of them when None), the
    questions the span metrics were computed on. `metrics` names the RAGAS
    metrics to judge, `rag.judge.DEFAULT_METRICS` when None. The judge reads
    the first `k` chunks, or, with `budget`, the first chunks that fit in that
    many tokens, the last one cut to fit (`rag.evaluation.within_budget`).
    """
    # Imported here: ragas is slow to load, and most evaluations do not use it.
    from rag.judge import DEFAULT_METRICS, METRICS, judge, judge_metrics, merge, summarize

    metrics = tuple(metrics or DEFAULT_METRICS)
    unknown = set(metrics) - set(METRICS)
    if unknown:
        raise ValueError(f"unknown RAGAS metrics {sorted(unknown)}; known: {', '.join(METRICS)}")

    _, retrieval = _setup(directory)
    chunks_directory = index_chunks(INDEXES / retrieval["index"])
    chunks = {(chunk.doc_id, chunk.index): chunk for chunk in load_chunks(chunks_directory)}
    chunks_config = retrieval["chunks_config"]
    items, _ = load_items(chunks_config["dataset"], chunks_config["rendering"],
                          {doc_id for doc_id, _ in chunks})
    items = {item["id"]: item for item in items}
    records = [record for record in _scored(directory, items, scored)[0]
               if items[record["id"]]["answer"]][:max_items]
    depth = {"budget": budget} if budget else {"k": k}
    path = directory / "evaluation" / f"{name(f'ragas-{judge_model}', depth)}.jsonl"
    path.parent.mkdir(exist_ok=True)
    # A question whose judging failed is judged again: its verdict is dropped
    # from the file, through a copy so that a stopped run loses none of the others.
    verdicts = read_jsonl(path)
    kept = [record for record in verdicts if "error" not in record]
    if len(kept) < len(verdicts):
        print(f"{len(verdicts) - len(kept)} failed questions in {path} are judged again")
        partial = path.with_suffix(".tmp")
        partial.unlink(missing_ok=True)
        append_jsonl(partial, kept)
        partial.replace(path)
    judged = merge(kept)

    def missing(record):
        return [name for name in metrics if name not in judged.get(record["id"], {})]

    todo = [record for record in records if missing(record)]
    print(f"{len(records)} questions to judge on {', '.join(metrics)} "
          f"({len(records) - len(todo)} done) by {judge_model}, "
          + (f"{budget} tokens" if budget else f"top {k}"))
    tokens = token_counter(chunks)

    def contexts_of(ranking):
        """The chunks the judge reads, as `build_text_for_llm` gives them."""
        if not budget:
            return [build_text_for_llm(chunks[(entry[0], entry[3])].original_text,
                                       chunks[(entry[0], entry[3])].metadata)
                    for entry in ranking[:k]]
        taken, _ = within_budget(ranking, [tokens(entry) for entry in ranking], budget)
        texts = []
        for entry, (_, _, end) in zip(ranking, taken):
            chunk = chunks[(entry[0], entry[3])]
            # The last chunk taken may be cut short: its text up to the cut.
            texts.append(build_text_for_llm(chunk.original_text[:end - chunk.start], chunk.metadata))
        return texts

    async def run():
        instances = judge_metrics(judge_model, requests_per_minute, metrics)
        semaphore = asyncio.Semaphore(workers)

        async def one(record):
            async with semaphore:
                contexts = contexts_of(record["ranking"])
                wanted = {name: instances[name] for name in missing(record)}
                return {"id": record["id"],
                        **await judge(record["question"], items[record["id"]]["answer"],
                                      contexts, wanted)}

        # A batch is written when its last question is judged, so a stopped
        # run loses at most one batch.
        batch_size = workers * 2
        for start in tqdm(range(0, len(todo), batch_size), desc="judging", unit="batch"):
            append_jsonl(path, await asyncio.gather(*map(one, todo[start:start + batch_size])))

    if todo:
        asyncio.run(run())
    judged = merge(read_jsonl(path))
    failed = sum(bool(missing(record)) for record in records)
    entry = {"judge_model": judge_model, **depth, "context": "build_text_for_llm",
             **summarize([judged[record["id"]] for record in records if record["id"] in judged],
                         f"{budget}tok" if budget else k, len(records), failed)}
    if entry["failed"]:
        print(f"{entry['failed']} questions could not be judged; their errors are in {path}")
    return entry


def evaluate(directory, ragas=None, max_items=None):
    """Score one run, and judge it if `ragas` names a judge; write and return the summary.

    `max_items` limits both to the first that many questions of the sample order.
    """
    path = directory / "evaluation" / "summary.json"
    previous = read_json(path) if path.exists() else {}
    summary = {**score_spans(directory, max_items), "ragas": previous.get("ragas", {})}
    write_json(path, summary)
    if ragas:
        k, budget = ragas.get("k", 5), ragas.get("budget")
        key = f"{ragas['judge_model']}-" + (f"budget={budget}" if budget else f"k={k}")
        summary["ragas"][key] = judge_run(
            directory, ragas["judge_model"], k, ragas.get("max_items", 200),
            ragas.get("metrics"), ragas.get("requests_per_minute"), ragas.get("workers", 8),
            max_items, budget
        )
        write_json(path, summary)
    print(f"{summary['run']}: {summary['metrics']}")
    return summary


def main():
    arguments = parse_arguments(__doc__.splitlines()[0])
    config = load_config(arguments.config, CONFIG_KEYS)
    ragas = config.get("ragas")
    if ragas is not None:
        check_keys(ragas, RAGAS_KEYS, f"{arguments.config}, ragas")
        if not ragas.get("judge_model"):
            raise ValueError(f"{arguments.config}, ragas: name the judge in judge_model")
        if "k" in ragas and "budget" in ragas:
            raise ValueError(f"{arguments.config}, ragas: give k or budget, not both")
    runs = [path for path in resolve(RESULTS, config.get("results"),
                                     (RETRIEVAL_DEPTH, RERANK_DEPTH), arguments.config)
            if (path / "ranking.jsonl").exists()]
    run_each(runs, lambda run: relative(run, RESULTS),
             lambda run: evaluate(run, ragas, config.get("max_items")),
             arguments.dry_run, arguments.keep_going)


if __name__ == "__main__":
    main()
