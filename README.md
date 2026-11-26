# A comprehensive benchmark of ingestion and retrieval strategies in RAG

Retrieval augmented generation (RAG) is an important technic in generative AI for providing large language models (LLMs) with external knowledge and making them suitable for real-world applications that require domain-specific knowledge that is beyond there training data.

When implementing a RAG system, there are various design choices that might influence the system’s performances: from how the knowledge-base is processed to how the relevent information is retrieved and presented to the LLM. This study evaluate and compare, on 8 datasets, the performances of various methods at each step of the RAG pipeline.

# Overview of RAG

## Why RAG?

In the last years, LLMs have shown remarkable performance across a variety of natural language processing (NLP) tasks, showing their potential for automating NLP related processes in various industries [(Raza et al. 2025)](https://www.nature.com/articles/s41598-025-98483-1). 

However, they still face significant limitations, especially in domain-specific or knowledge-intensive tasks, notably producing “hallucinations” (def + citation) when handling queries beyond their training data. These limitations make the direct use of LLMs in sensitive applications very challenging. 

RAG aims to solve these limitations by providing to the LLMs relevant information retrieved from external knowledge bases. By referencing external knowledge, RAG effectively reduces the problem of generating factually incorrect content and allows applications to domain-specific tasks.

## What is RAG?

Given a knowledge base (generally comprised of documents), RAG comprises 2 phases: an offline or ingestion phase and an online or inference phase. In the ingestion phase, documents are processed, transformed, and saved such that there contents can be retrieved in an efficient manner. These contents are then retrieved during the inference phase, using various information retrieval (IR) technics, to inform a large language model that answer user queries.

![RAG pipeline: ingestion and inference](experiments/figures/rag-pipeline.svg)

### Ingestion

The ingestion consists of the following steps:

1. Chunking: documents are divided into smaller passages called “chunks”
2. Chunk augmentation: documents are then optionally augmented with contextual information about the source document.
3. Embedding: chunks are then embedded into vector representations using embedding models. These models are trained such as two chunks of similar meaning get similar embedding vectors.

### Inference

Given a user query or prompt, the inference phase comprises 2 steps: *retrieval* and *generation*. The retrieval step consists in retrieving the most relevant document passages or chunks according to the user query. This can be done for example by considering chunks which embedding vectors are the most similar to the embedding vector of the query: this called dense retrieval.

In the generation step, the retrieved chunks are then given to the LLM along with the user query to generate the final answer.

# Scope of the study

The main performance bottleneck in RAG systems today is the retrieval component since the quality of the LLM response during generation directly depends on the quality of the retrieved knowledge (Akarsu et al. 2026). Therefore, this study focusses on retrieval, the generation part being out of the considered scope.  This is not limited to the exact retrieval technic being used, but also cover the ingestion phase (chunking and embedding) which determine how documents are segmented into chunks and how retrieval will be done.

In addition,  we consider the context of open-domain RAG with unstructured knowledge base, as opposed to closed domain (e.g. with a fixed document structure that could be exploited for retrieval) where the RAG system can be tailored to the domain and its specificities to optimize retrieval performances.

In the following, I will go through the experimental setup: considered datasets, chunking and chunk augmentation methods, embedding models, retrieval technics, and evaluation metrics.

# Experimental setup

## Datasets

## Chunking Methods

Document chunking fundamentally impacts RAG by determining how source materials are segmented before indexing. Recent studies demonstrate that chunking strategies impact downstream task performance and that LLMs exhibit sensitivity to passage format and structure (Bradland et al. 2025), hence showing the importance of choosing the right chunking method for optimal RAG performances. In this study we consider 5 chunking methods that cover the main categories from the literature. They are presented in the folowing table:

| Category | Method | Description | Params |
| --- | --- | --- | --- |
| Length-first | Fixed size | Splits documents into chunks of the same size | Maximum chunk length (max_token), Overlap between chunks |
| Structure preserving | Sentence | Splits documents into chunks that maintains paragraph and sentence boundaries | Same as Fixed size |
| Structure preserving | Markdown (for markdown and html documents) | Splits documents into structured sections using markdown headers | Same as Fixed size |
| Semantic | Semantic | Semantic boundaries are introduced when adjacent segments become dissimilar in embedding space. | Similarity threshold |
| LLM-Based | LumberChunker | A Large Language Model is used to infer chunk boundaries by detecting topic shifts |  |

## Chunk augmentation methods

Chunk augmentation are technics used to transform or add information to the chunks. This is can be useful in various cases particularly when chunks lack contextual informations about their parent documents. The following table presents the considered methods and the rational behind each one.

| Name | Description |
| --- | --- |
| Document title | Given a document, an LLM is called to extract the document title which is then added to each chunk of the document. |
| Document summary | Given a document, an LLM is called to summarize the document. The summary is then added to each chunk of the document. |
| Contextual chunking | Given a document and a chunk, an LLM is called to describe the chunk context within the document. The chunk context to the chunk. |
| Hypothetical questions | Given a chunk, an LLM is called to generate a set of questions that the chunk might answer. The questions are then added to the chunk. |
| Keywords | Given a chunk, an LLM is called to generate a set of keywords related to the chunk, which are then added to the chunk. |
| Chunk summary | Given a chunk, an LLM is called to generate a summary of the chunk. The summary is then used during the embedding instead of the chunk content. |

## Retrieval methods

Given a knowledge base, a retrieval technic takes a query and return the return the most relevent chunks/documents in the knowledge base. It determines which information is provided to the LLM during the generation phase. As a result, it has a huge impact on the generated answers and the quality of the system.

In this study we consider 6 diferent methods constructed using 3 base retrieval technics (dense, sparse, and hybrid) plus an optional reranking step.

Dense ranks the chunks based on their similarity to the user query in the embeding space. Sparse uses a ranking function called BM25 (based on TF-IDF) that consider exact matches between query terms and chunk terms. Chunks with higher match on important terms are ranked at top. Hybrid combines the two approches and uses a rank fusion technics to compute a final ranking.

Semantic similarity (dense) and BM25 are just proxies to the notion of relevence, but does not ensure that a chunk is indeed relevant to a user query. Reranking aims to close this gap with a better identification on relevent chunks. While several methods exist, we consider in this study a fondation reranker model (bge-reranker-m3) trained to rerank a set of documents based on their on their relevence to a query.

| Name | Description |
| --- | --- |
| Dense | Ranks the chunks based on their similarity to the user query in the embeding space. Keeps the *k* most similar chunks |
| Sparse | Uses the BM25 ranking function (based on TF-IDF) that consider exact matches between query terms and chunk terms. Keeps the *k* chunks with higher match on important terms. |
| Hybrid | Combines *dense* and *sparse* approches and uses a rank fusion technics to compute a final ranking. |
| Dense + rerank | Retrieve *K=50* chunks with *dense*. Calls the reranker models to rerank the chunks. Return the top-*k* |
| Sparse + rerank | Retrieve *K=50* chunks with *sparse*. Calls the reranker models to rerank the chunks. Return the top-*k* |
| Hybrid + rerank | Retrieve *K=50* chunks with *hybrid*. Calls the reranker models to rerank the chunks. Return the top-*k* |

## Evaluation metrics

# Benchmark results

## Comparing chunking methods

## Comparing chunk augmentation methods

## Comparing retrieval technics and reranking

## End-to-end performances of some configurations

# Discussion