# CampusOne AI

**Document-grounded university question answering using retrieval-augmented generation (RAG).**

CampusOne AI is a collaborative student project for Bennett University. It routes natural-language questions, retrieves relevant university document excerpts and generates answers with source references.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)

## Explore the implementation

| Component | Location |
| --- | --- |
| Integrated backend, retrieval, agents and tests | [feature/integration](../../tree/feature/integration) |
| Web interface and frontend tests | [frontend](../../tree/frontend) |
| Backend setup and technical documentation | [Backend README](../../blob/feature/integration/README.md) |
| Frontend setup | [Frontend README](../../blob/frontend/frontend/README.md) |

## Architecture

```mermaid
flowchart LR
 A[Student question] --> B[Intent router]
 B --> C[Document retrieval]
 C --> D[Domain agent]
 D --> E[Answer and sources]
```

## Engineering highlights

- Multi-domain routing and clarification when uncertain.
- Sentence Transformers, FAISS and BM25 retrieval in the integration branch.
- Groq-hosted language model and deterministic routing fallback.
- FastAPI backend and separate web interface.

## Project status

The implementation is split across development branches. End-to-end live integration has not been independently verified. The project is an information assistant, not a university transaction or student-record system.

## Contributors

Collaborative development by [Harsh Agarwal](https://github.com/harsh371-coder) and [Sugrrsec](https://github.com/Sugrrsec). See the commit history for individual contributions.

---

## Original project overview

# CampusOne AI

## One Front Door for Everything

CampusOne AI is a university assistant designed for Bennett University.

The system accepts a student's question through one chat interface,
understands the topic, routes the question to the correct knowledge
area, retrieves relevant university information, and generates a
grounded answer with sources.

## Supported Domains

- IT
- HR_ADMIN
- FEES
- FACILITIES

## Core Capabilities

- Topic/domain routing
- Intent detection
- Routing confidence
- Clarification when uncertain
- Multi-topic questions
- Grounded answers using university knowledge
- Source citation
- Routing accuracy evaluation
- End-to-end resolution evaluation

## Technology

- Python 3.11
- FastAPI
- Mistral
- Sentence Transformers
- FAISS
- PyMuPDF
- GitHub

## Project Structure

backend/
- router/
- rag/
- agents/
- schemas/
- config/
- services/

data/
- raw/
- processed/

evaluation/
tests/
docs/

## Development

Each team member uses their own Python virtual environment.

The virtual environment is NOT committed to Git.

All members use the same requirements.txt.

## Branches

main   → stable project
develop → integration branch
feature/* → individual work