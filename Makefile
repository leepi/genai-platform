.PHONY: up down logs health ingest test build-ui

up:            ## Start app + postgres + redis
	docker compose up --build -d

down:          ## Stop and remove the stack
	docker compose down

logs:          ## Tail service logs
	docker compose logs -f

health:        ## Check the API health endpoint
	curl -s http://localhost:8000/api/health

ingest:        ## Ingest the division knowledge bases into pgvector
	curl -s -X POST http://localhost:8000/api/ingest -H 'Content-Type: application/json' -d '{}'

test:          ## Run the python test suite (offline)
	python -m pytest -q

build-ui:      ## Build the React console into web/dist
	cd web && npm install && npm run build
