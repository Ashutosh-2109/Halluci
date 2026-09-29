# Halluci: Architecture & Technology Stack Justification

This document details the architectural choices made for the Halluci project, the role of each technology, and the rationale behind rejecting viable alternatives.

---

## 1. The Chrome Extension (Frontend UI)
**Tech Stack:** Vanilla HTML, CSS, JavaScript (Manifest V3)
**Role:** Captures the AI response directly from platforms like ChatGPT and Claude by parsing the DOM, and displays a sleek, real-time hallucination risk dashboard.

*   **Why we chose it:** A vanilla extension is extremely lightweight. It requires no build pipeline (like Webpack or Vite), loads instantly, and has minimal memory overhead. Vanilla DOM parsing is sufficient for ChatGPT's structure.
*   **Alternatives Rejected:**
    *   *React/Vue Extension:* Rejected because it introduces unnecessary bundle size and build complexity for a UI that fundamentally consists of a single popup window and a lightweight content script.

## 2. The Backend Engine
**Tech Stack:** Python + FastAPI
**Role:** Orchestrates the pipeline: receives the text, triggers claim extraction, queries the vector database for evidence, runs the inference model, and returns the result.

*   **Why we chose it:** Python is the undisputed lingua franca for machine learning. FastAPI is asynchronous, blazing fast (built on Starlette), and automatically generates Swagger documentation. It handles concurrent requests from the extension effortlessly.
*   **Alternatives Rejected:**
    *   *Flask / Django:* Flask lacks built-in async support which is crucial when waiting for ML model inferences. Django is too monolithic and heavy for a microservice architecture.
    *   *Node.js / Express:* Rejected because bridging Node.js with complex ML pipelines (PyTorch/HuggingFace) introduces IPC bottlenecks or requires rewriting ML code into less-mature JS equivalents.

## 3. Claim Extraction
**Tech Stack:** NLTK (Natural Language Toolkit)
**Role:** Splits a large block of AI-generated text into atomic, verifiable sentences (claims).

*   **Why we chose it:** NLTK's `sent_tokenize` is robust, extremely fast, and doesn't require a GPU. It perfectly bridges the gap before moving to complex LLM-based extractions.
*   **Alternatives Rejected:**
    *   *LLM Prompting (e.g., OpenAI API):* Rejected for the initial pipeline to ensure the backend remains 100% local, free, and fast.
    *   *spaCy:* SpaCy is excellent but involves loading larger models (e.g., `en_core_web_sm`) which consumes more memory and adds startup time compared to NLTK's lightweight regex-based tokenization.

## 4. Retrieval-Augmented Generation (RAG)
**Tech Stack:** `sentence-transformers` + Qdrant
**Role:** Finds factual evidence related to the extracted claim from a curated knowledge base.

*   **Why we chose it:** 
    *   *Embedding Model:* `all-MiniLM-L6-v2` is incredibly fast, small (~80MB), and punches above its weight in semantic search accuracy. 
    *   *Vector DB:* Qdrant is written in Rust, extremely fast, and crucially, supports an in-memory mode (`:memory:`) which makes local prototyping and testing painless.
*   **Alternatives Rejected:**
    *   *Pinecone / Weaviate:* Pinecone requires a cloud connection (cannot run strictly offline/locally).
    *   *Raw FAISS:* FAISS is great, but lacks the developer-friendly CRUD operations and payload filtering that Qdrant provides out-of-the-box.

## 5. Machine Learning (Natural Language Inference)
**Tech Stack:** DeBERTa-v3 + LoRA (via Hugging Face `peft`)
**Role:** Compares the Claim against the Evidence to predict Entailment (Supported), Contradiction, or Neutral.

*   **Why we chose it:**
    *   *Model:* `microsoft/deberta-v3-base` represents the state-of-the-art for NLI tasks, outperforming BERT and RoBERTa by using disentangled attention.
    *   *Fine-Tuning:* LoRA (Low-Rank Adaptation) freezes the base model and only trains a tiny fraction of parameters. This means we can train a highly accurate claim verification model on a standard consumer GPU without running out of VRAM.
*   **Alternatives Rejected:**
    *   *Full Fine-Tuning:* Rejected because updating 86M+ parameters requires massive VRAM and takes significantly longer, with minimal gains over LoRA.
    *   *Generative LLMs (e.g., LLaMA 3):* Using a 7B+ parameter model just to classify text is computationally wasteful. A targeted NLI cross-encoder is much faster, cheaper, and often more accurate for strict fact-checking bounds.

## 6. Deployment & Hardware Considerations
**Tech Stack Focus:** Local execution vs. Cloud VMs
**Role:** Defining the infrastructural requirements to run the FastAPI backend stably.

*   **Memory Footprint:** 
    *   The `all-MiniLM-L6-v2` embedding model takes up ~90 MB.
    *   The `cross-encoder/nli-deberta-v3-small` NLI model takes up ~568 MB.
    *   Combined with Python, PyTorch, and FastAPI overhead, the backend consumes **1 GB - 1.5 GB of RAM** in active memory.
*   **Why we strongly recommend Local Deployment (`start_halluci.bat`):**
    *   The extension is entirely free to run locally and leverages your personal computer's abundant RAM without any bandwidth latency.
*   **Alternatives Rejected:**
    *   *Free-Tier Cloud Deployment (Render Free, Railway Free):* Rejected because free tiers hard-cap RAM at 512 MB. Attempting to load PyTorch and the DeBERTa model simultaneously on these platforms results in an immediate Out-Of-Memory (OOM) crash. Cloud deployment requires a paid VPS (like a $5-$10 Hetzner or DigitalOcean droplet with at least 2GB RAM).
