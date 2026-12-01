# Roadmap

## Done
- Repo structure, CI (ruff + pytest), unit and API tests
- CIFAKE baseline (EfficientNet-B0) with measured in-distribution and cross-generator results
- ONNX export verified against PyTorch; CPU serving through FastAPI
- LangGraph agent: rule-based fusion, local-LLM explanations with template fallback
- PostgreSQL + pgvector report cache; one-command Docker Compose
- Demo page at `/`

## Future work (not built)
- Train on several generators and evaluate on a held-out one (leave-one-generator-out)
- A paired image-and-text test set, to measure whether fusion beats the image detector alone
- Text perplexity signal
- Chrome extension (Manifest V3) calling the local API
- Temporal (CNN-RNN) video detector
