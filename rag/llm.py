"""The LLM client, and the one call every generated method makes.

Shared by `chunking.lumberchunker` and `augmentation`: the plain OpenAI client
against any OpenAI-compatible endpoint, with the same handling of rate limits
and empty answers wherever a model is asked for something.

No model is named here or anywhere else in the library: every function that
calls one takes `model`, the name the endpoint serves it under. Which models a
run uses is the experimenter's choice, and a default would make a result depend
on a name buried in the code, and break on any endpoint that does not serve it.
Prefer a model that is not a reasoning one: the methods give small output
budgets, which a reasoning model spends before it answers.

Every client built here also counts what its calls cost, so the methods can be
compared by cost as well as by score. The endpoint reports the tokens of each
chat, embedding and rerank answer in its `usage`, and a hook on the HTTP
client adds them up as the answers arrive, which reaches calls made inside
other libraries too -- the semantic chunkers embed through LlamaIndex's client,
built with `count_usage` as its hook. `usage()` reads the totals and
`usage_since` what a stretch of work added to them. The endpoint used here
reports an embedding's tokens in o200k_base, not in the model's own tokenizer:
"hello world" is 2 tokens, bge-m3's tokenizer makes 5, and six English and
Polish texts matched o200k_base exactly (measured 2026-10-27). Tokens are the cost to
compare for the LLM methods: their time is mostly spent under the endpoint's
128,000 input tokens a minute, and the minutes waited out after a refusal are
counted apart, as `rate_limit_seconds`.

The endpoint limits each model by requests a minute as well as by tokens:
openweight-medium is allowed 100 requests and 246,000 tokens. Waiting a minute
only after a refusal did not keep a run under them. `chunk_summary` on Qasper
(5,497 chunks of 256 tokens, one short request each) was refused, waited, was
refused again, and stopped at the fifth refusal of one call (2026-11-17): the
OpenAI client retries a 429 twice by itself, so each refused attempt spent
three requests of the next minute. `limit_rate` gives a model its limits, and
a request hook on every client built here holds each chat request back until
the last minute's requests to that model leave room for it. Because the hook
sees each HTTP request, it paces the client's own retries too. The window is
kept per model for the whole process, not per client: the endpoint counts a
model's requests whichever client sent them, and a new run builds a new
client. The time held back is counted as `pacing_seconds`.
"""

import json
import os
import threading
import time
from collections import Counter, defaultdict, deque
from dotenv import load_dotenv
from openai import DefaultHttpxClient, OpenAI, RateLimitError

load_dotenv(override=True)
# The routes whose answers report tokens, and the name each is counted under.
ROUTES = {"/chat/completions": "llm", "/embeddings": "embedding", "/rerank": "rerank"}

# Totals for the whole process, and for each thread: the reranker scores many
# questions at once, one per thread, and each question's share is its thread's.
_lock = threading.Lock()
_totals = Counter()
_local = threading.local()


def _count(**amounts):
    with _lock:
        _totals.update(amounts)
    if not hasattr(_local, "totals"):
        _local.totals = Counter()
    _local.totals.update(amounts)


def count_usage(response):
    """Add the tokens an answer of the endpoint reports to the totals.

    An httpx response hook: `get_client` installs it, and a client built
    elsewhere can be given it as `event_hooks={"response": [count_usage]}`.
    LLM calls count `llm_input_tokens` and `llm_output_tokens`, embeddings
    `embedding_tokens` and reranking `rerank_tokens`, each with its
    `..._requests`.
    """
    kind = next((name for route, name in ROUTES.items()
                 if response.request.url.path.endswith(route)), None)
    if kind is None or response.status_code != 200:
        return
    response.read()
    usage = response.json().get("usage") or {}
    if kind == "llm":
        _count(llm_input_tokens=usage.get("prompt_tokens", 0),
               llm_output_tokens=usage.get("completion_tokens", 0), llm_requests=1)
    else:
        _count(**{f"{kind}_tokens": usage.get("prompt_tokens", 0), f"{kind}_requests": 1})


def count_cached(kind, texts, tokens, seconds):
    """Count what a cache answered in place of the endpoint as if it had been sent.

    `kind` is a name from `ROUTES`, "embedding" for the semantic chunkers'
    cache. `tokens` and `seconds` are what those texts cost when they were
    first sent: the tokens are added to `<kind>_tokens`, and the seconds are
    counted as `<kind>_cached_seconds` for the caller to add to the time it
    measures, so a run that reads from the cache still records what its
    method costs. `<kind>_cached_texts` says how many texts came from it.
    """
    _count(**{f"{kind}_tokens": tokens, f"{kind}_cached_texts": texts,
              f"{kind}_cached_seconds": float(seconds)})


def usage(thread=False):
    """The tokens, requests and rate-limit waits counted so far, as a Counter.

    For the whole process, or with `thread`, only the calling thread's.
    """
    if thread:
        return Counter(getattr(_local, "totals", Counter()))
    with _lock:
        return Counter(_totals)


def usage_since(before, thread=False):
    """What was counted since `before`, a `usage()` taken earlier, without the zeros."""
    after = usage(thread)
    after.subtract(before)
    return {name: round(value, 3) if isinstance(value, float) else value
            for name, value in sorted(after.items()) if value}


def wait_for_rate_limit(seconds=60):
    """Wait out a rate-limit refusal, and count the wait as `rate_limit_seconds`."""
    print(f"Waiting {seconds}s for rate limits...")
    time.sleep(seconds)
    _count(rate_limit_seconds=float(seconds))


# Each limited model's (requests a minute, tokens a minute), and the time and
# input tokens of each chat request sent to it within the last window. The
# window is a second longer than the endpoint's minute: a request is timed
# when it leaves, and the endpoint counts it when it arrives.
WINDOW_SECONDS = 61
_limits = {}
_sent = defaultdict(deque)
_pace_lock = threading.Lock()
_encoding = None


def limit_rate(model, requests_per_minute=None, tokens_per_minute=None):
    """Keep chat requests to `model`, from every client `get_client` builds, under these limits.

    `requests_per_minute` and `tokens_per_minute` are the limits the endpoint
    gives `model`; None leaves that one unlimited. Tokens are the prompt's,
    counted in tiktoken's cl100k_base, which only estimates the endpoint's own
    count: give a limit a little under the endpoint's if refusals still come.
    A refusal is still waited out by `call_llm`.
    """
    _limits[model] = (requests_per_minute, tokens_per_minute)


def _prompt_tokens(body):
    """The tokens of a chat request's messages, in cl100k_base."""
    global _encoding
    if _encoding is None:
        import tiktoken
        _encoding = tiktoken.get_encoding("cl100k_base")
    return sum(len(_encoding.encode(message["content"]))
               for message in body.get("messages", [])
               if isinstance(message.get("content"), str))


def pace_request(request):
    """Hold a chat request back until its model's limits leave room for it.

    An httpx request hook, which `get_client` installs. Requests to a model
    `limit_rate` was not given pass at once. One request over the token limit
    on its own is sent once the window is empty, rather than never.
    """
    if not request.url.path.endswith("/chat/completions"):
        return
    body = json.loads(request.read() or b"{}")
    limits = _limits.get(body.get("model"))
    if limits is None:
        return
    requests_per_minute, tokens_per_minute = limits
    tokens = _prompt_tokens(body) if tokens_per_minute else 0
    waited = 0.0
    with _pace_lock:
        sent = _sent[body["model"]]
        while True:
            now = time.monotonic()
            while sent and sent[0][0] <= now - WINDOW_SECONDS:
                sent.popleft()
            too_many = requests_per_minute and len(sent) >= requests_per_minute
            too_long = tokens_per_minute and sent and \
                sum(count for _, count in sent) + tokens > tokens_per_minute
            if not (too_many or too_long):
                break
            wait = sent[0][0] + WINDOW_SECONDS - now
            time.sleep(wait)
            waited += wait
        sent.append((time.monotonic(), tokens))
    if waited:
        _count(pacing_seconds=waited)


def get_client(api_key=None, api_base=None, proxy=None, timeout=60.0, **kwargs):
    """Build an OpenAI client for any OpenAI-compatible endpoint.

    `api_key` and `api_base` default to OPENAI_API_KEY and OPENAI_API_BASE.
    `proxy` is an http(s) proxy URL, as in `chunking.semantic.openai_embedding`.
    Its chat requests keep to the limits `limit_rate` set.
    """
    options = {"proxy": proxy, "timeout": timeout} if proxy else {}
    http_client = DefaultHttpxClient(event_hooks={"request": [pace_request],
                                                  "response": [count_usage]}, **options)
    return OpenAI(
        api_key=api_key or os.getenv("OPENAI_API_KEY", ""),
        base_url=api_base or os.getenv("OPENAI_API_BASE"),
        http_client=http_client,
        **kwargs,
    )


def call_llm(prompt, model, client=None, max_output_tokens=512, attempts=5,
             system=None, temperature=0.0, response_format=None):
    """Send `prompt` as a single user message and return the model's answer.

    `client` defaults to `get_client()`. `system` is an optional system message
    sent ahead of the prompt, and `response_format` is passed to the endpoint
    as it is, as in `{"type": "json_object"}`.

    A rate-limited call waits a minute and is tried again, up to `attempts`
    times. The endpoint used here counts input tokens per minute, so a minute's
    wait is what clears its limit; one with a longer window needs more
    `attempts`. Anything else raises, and so does an empty answer:
    an experiment that quietly mixes augmented and bare chunks measures nothing.
    """
    client = client or get_client()
    messages = [{"role": "user", "content": prompt}]
    if system:
        messages.insert(0, {"role": "system", "content": system})
    options = {"response_format": response_format} if response_format else {}
    for attempt in range(attempts):
        try:
            completion = client.chat.completions.create(
                model=model,
                temperature=temperature,
                max_tokens=max_output_tokens,
                messages=messages,
                **options,
            )
            break
        except RateLimitError:
            if attempt == attempts - 1:
                raise
            wait_for_rate_limit()
    answer = (completion.choices[0].message.content or "").strip() if completion.choices else ""
    if not answer:
        raise ValueError(f"{model} returned an empty answer")
    return answer
