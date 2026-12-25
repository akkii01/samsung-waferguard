.PHONY: data features train eval index serve test all

data:
	python -m waferguard.data.sop_corpus
	python -m waferguard.data.wafer_maps
	python -m waferguard.data.fab_context

features:
	python -m waferguard.features.polar
	python -m waferguard.features.telemetry

train:
	python -m waferguard.models.trainer

eval:
	python -m waferguard.evaluation.vision_eval
	python -m waferguard.evaluation.agent_eval

index:
	python -m waferguard.rag.retriever

test:
	pytest -v

serve:
	uvicorn waferguard.api.main:app --host 0.0.0.0 --port 8000

all: data features train index eval test