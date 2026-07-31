PY := .venv/bin/python

.PHONY: help install ingest reindex ask chat search serve eval test clean

help:
	@echo "make install   create the venv and install dependencies"
	@echo "make ingest    index everything in data/"
	@echo "make reindex   re-embed everything from scratch"
	@echo "make chat      interactive Q&A in the terminal"
	@echo "make serve     web UI + REST API on http://127.0.0.1:8000"
	@echo "make eval      compare retrieval configurations on eval/questions.yaml"
	@echo "make test      run the test suite"
	@echo "make clean     delete the index (keeps documents and the model cache)"
	@echo ""
	@echo 'make ask Q="your question"'
	@echo 'make search Q="your query"   # retrieval only, no API call'

install:
	python3 -m venv --copies .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -e .
	@test -f .env || cp .env.example .env
	@echo "Done. Put documents in data/, add your key to .env, then: make ingest"

ingest:
	$(PY) -m app.cli ingest -v

reindex:
	$(PY) -m app.cli ingest --rebuild -v

ask:
	@test -n "$(Q)" || (echo 'usage: make ask Q="your question"'; exit 1)
	$(PY) -m app.cli ask "$(Q)"

search:
	@test -n "$(Q)" || (echo 'usage: make search Q="your query"'; exit 1)
	$(PY) -m app.cli search "$(Q)"

chat:
	$(PY) -m app.cli chat

serve:
	$(PY) -m app.cli serve --reload

eval:
	$(PY) -m eval.run_eval

eval-answers:
	$(PY) -m eval.run_eval --answers

test:
	$(PY) -m pytest tests -q

clean:
	rm -rf storage/faiss_index storage/manifest.json
	@echo "Index cleared. Run 'make ingest' to rebuild."
