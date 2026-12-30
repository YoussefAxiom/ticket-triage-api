.PHONY: install train run test clean

install:
	pip install -r requirements.txt

train:
	python -m training.train

run:
	uvicorn app.main:app --reload --port 8000

test:
	pytest

clean:
	rm -f models/*.joblib
