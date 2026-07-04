setup:
	conda env create -f environment.yml
	conda activate finance-rag

ingest:
	python ingest.py

embed:
	python vectorstore.py

test:
	pytest tests/ -v

lint:
	ruff check . --select E,W,F --ignore E501,E402

run:
	python app.py

deploy:
	git push origin main

.PHONY: setup ingest embed test lint run deploy
