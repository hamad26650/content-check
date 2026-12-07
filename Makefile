.PHONY: setup data train serve test report
PYTHON ?= python
NPM ?= npm

setup:
	$(PYTHON) -m pip install -r requirements.txt
	$(NPM) --prefix frontend ci

data:
	$(PYTHON) scripts/acquire_datasets.py
	$(PYTHON) scripts/data_audit.py

train:
	$(PYTHON) -m ml.nlp.train
	$(PYTHON) -m ml.nlp.transformer_train
	$(PYTHON) -m ml.nlp.transformer_eval
	$(PYTHON) -m ml.nlp.merge_metrics
	$(PYTHON) -m ml.nlp.benchmark
	$(PYTHON) -m ml.image.train
	$(PYTHON) -m ml.image.benchmark

serve:
	$(PYTHON) scripts/serve.py

frontend:
	$(NPM) --prefix frontend run dev -- --host 127.0.0.1

test:
	$(PYTHON) -m pytest -q
	$(NPM) --prefix frontend test
	$(NPM) --prefix frontend run lint
	$(NPM) --prefix frontend run build

report:
	$(PYTHON) report/build_report.py

presentation:
	$(PYTHON) report/build_presentation.py

.PHONY: presentation
