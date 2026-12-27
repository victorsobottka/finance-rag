setup:
	conda env create -f step0_setup/environment.yml
	conda activate finance-rag

ingest:
	python -m step2_index.ingest

embed:
	python -m step2_index.vectorstore

test:
	pytest tests/ -v

lint:
	ruff check . --select E,W,F --ignore E501,E402

run:
	python app.py

deploy:
	git push origin main

.PHONY: setup ingest embed test lint run deploy
