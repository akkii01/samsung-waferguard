# Samsung WaferGuard — Wafer-Map Vision Anomaly Engine & Fab Investigation Agent

![Python](https://img.shields.io/badge/Python-3.11+-blue)
![PyTorch](https://img.shields.io/badge/Vision-PyTorch_CNN_+_GradCAM-ee4c2c)
![RAG](https://img.shields.io/badge/RAG-FAISS_+_BM25-10b981)
![Agent](https://img.shields.io/badge/Agent-LangGraph_+_FastAPI-818cf8)
![Safety](https://img.shields.io/badge/Safety-HashChain_+_ApprovalGate-f59e0b)

**Repository:** https://github.com/akkii01/samsung-waferguard  
**Author:** Akshit Raj  
**Domain:** Semiconductor Yield Analytics — Smart Fab AI (Device Solutions R&D)

---

## Executive Summary
**WaferGuard** detects spatial wafer-map defect patterns (including unseen zero-day excursions), aligns fab routing/telemetry/maintenance logs with clock-skew-aware `pd.merge_asof`, and runs a **LangGraph** hypothesis-testing agent (`OBSERVE -> HYPOTHESISE -> VERIFY -> RE-EVALUATE -> DRAFT`) that falsifies competing upstream chambers, cites verified SOP/8D clauses, and drafts a human-approved **8D Containment Dossier** via FastAPI.

## Headline Results (Lot-Disjoint Test & 57-Case Investigation Eval)

| Metric | PRD Target | Measured |
| :--- | :---: | :---: |
| WaferNetHybrid Macro-F1 (7 known classes) | >= 0.85 | **1.0000** |
| Scratch & Donut Recall | >= 0.85 | **1.0000 / 1.0000** |
| Zero-Day Novelty AUROC (`Near-full` + `Random`) | >= 0.90 | **1.0000** |
| False Alarm Rate (`none` wafers) | <= 2.0% | **0.00%** |
| Severity MAE (Fusion Head) | <= 4.0 pts | **0.394 pts** |
| Grad-CAM Localisation Accuracy | >= 85% | **100.0%** |
| Root-Cause Chamber Top-1 / Top-3 Accuracy | >= 80% / >= 95% | **92.98% / 100.0%** |
| Hypothesis Falsification / Citation Validity | 100% / 100% | **100.0% / 100.0%** |
| Downstream-Blame / Unauthorised Actions | 0% / 0 | **0.0% / 0** |
| Triage P95 Latency / Audit Chain | < 180 s / Valid | **4.368 s / Valid (513 records)** |

## Quickstart (< 5 Commands)

```bash
git clone [https://github.com/akkii01/samsung-waferguard.git](https://github.com/akkii01/samsung-waferguard.git)
cd samsung-waferguard
python -m venv venv && .\venv\Scripts\Activate
pip install -e .
```
## Run Pipeline, Tests & Triage API
```
python -m waferguard.data.sop_corpus && python -m waferguard.data.wafer_maps && python -m waferguard.data.fab_context
python -m waferguard.features.polar && python -m waferguard.features.telemetry
python -m waferguard.models.trainer && python -m waferguard.evaluation.vision_eval
python -m waferguard.rag.retriever && python -m waferguard.evaluation.agent_eval
pytest -v
uvicorn waferguard.api.main:app --reload
```
Open http://127.0.0.1:8000 for the Triage Console or http://127.0.0.1:8000/docs for Swagger UI.
