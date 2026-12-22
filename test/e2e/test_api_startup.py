"""Starting the API: boot-time checks, configuration and error codes.

The first leg of the journey -- before anything is ingested, the service has
to come up, say what it is configured with, and answer sanely when the index
is empty or the vector database is down.
"""

import pytest
from fastapi.testclient import TestClient

import api.clients.llm as llm
import api.services.retrieval as retrieval
import ingestion.clients.vectordb as vectordb
from api.main import app

from conftest import base_env
from helpers import CODE_COLLECTION, VECTOR_SIZE, requires_qdrant

@pytest.mark.Startup
class TestStartup:
    # The service comes up and reports its effective configuration.
    @requires_qdrant
    def test_the_api_starts_and_logs_its_configuration(self, pipeline):
        with TestClient(app) as client:
            assert client.get("/health").status_code == 200

        logs = pipeline.logs.text
        assert "starting knowledge API" in logs
        assert CODE_COLLECTION in logs
        assert "embedding model=test-model" in logs
        assert "llm model=test-llm" in logs

    # Secrets are reported as present/absent, never printed.
    @requires_qdrant
    def test_the_startup_banner_never_prints_a_secret(self, pipeline):
        with TestClient(app):
            pass

        logs = pipeline.logs.text
        assert "LLM_API_KEY=set" in logs
        assert "test-key" not in logs

    # An index that was never built is called out by name, with the command
    # that fills it -- the operator must not have to guess.
    @requires_qdrant
    def test_an_empty_index_is_reported_at_startup(self, pipeline):
        vectordb.ensure_collection(CODE_COLLECTION, VECTOR_SIZE)

        with TestClient(app):
            pass

        logs = pipeline.logs.text
        assert "EMPTY" in logs
        assert "python -m ingestion.bin" in logs

    # Once ingestion has run, the same banner reports how much is indexed.
    @requires_qdrant
    def test_a_populated_index_is_reported_at_startup(self, pipeline):
        pipeline.workspace.install_samples()
        assert pipeline.run() == 0
        pipeline.logs.clear()

        with TestClient(app):
            pass

        assert "indexed chunks" in pipeline.logs.text
        assert "EMPTY" not in pipeline.logs.text

    # /health is the liveness probe: it must answer, and it must not depend
    # on Qdrant being up.
    @requires_qdrant
    def test_health_answers(self, pipeline):
        response = pipeline.client.get("/health")

        assert response.status_code == 200
        assert response.json() == {"status": "ok"}

    # A missing required setting fails fast, naming the variable at fault.
    def test_a_missing_required_setting_names_the_variable(self, configure):
        configure(**{**base_env("/tmp/nowhere", "http://localhost:6333"),
                     "QDRANT_URL": None})

        with pytest.raises(RuntimeError, match="QDRANT_URL"):
            with TestClient(app):
                pass

    # A vector database that is down must not keep the service from starting:
    # /health is what tells an orchestrator the process is alive, and the
    # lifespan banner is best-effort by design. An unreachable Qdrant used to
    # exit the process from inside the banner, crash-looping the service.
    def test_the_api_starts_even_when_qdrant_is_down(self, configure):
        configure(**base_env("/tmp/nowhere", "http://127.0.0.1:1/"))

        with TestClient(app) as client:
            assert client.get("/health").status_code == 200


@pytest.mark.Startup
class TestRequestValidation:
    # The request contract is enforced before anything is embedded.
    @pytest.mark.parametrize("payload", [
        {},                                  # question missing
        {"question": ""},                    # below min_length
        {"question": "x" * 2001},            # above max_length
    ])
    def test_an_invalid_ask_payload_is_rejected(self, pipeline, payload):
        response = pipeline.client.post("/ask", json=payload)

        assert response.status_code == 422

    @pytest.mark.parametrize("payload", [
        {"top_k": 5},                        # query missing
        {"query": "x", "top_k": 0},          # below ge=1
        {"query": "x", "top_k": 51},         # above le=50
        {"query": "x", "top_k": "many"},     # not an int
    ])
    def test_an_invalid_search_payload_is_rejected(self, pipeline, payload):
        response = pipeline.client.post("/search", json=payload)

        assert response.status_code == 422

    # Querying before ingestion has run is a 503 naming the command to run,
    # not an empty 200 that looks like "nothing matches".
    @requires_qdrant
    def test_a_query_before_any_ingestion_returns_503(self, pipeline):
        response = pipeline.client.post(
            "/search", json={"query": "layer", "top_k": 5})

        assert response.status_code == 503
        assert "python -m ingestion.bin" in response.json()["detail"]
        assert "empty index" in pipeline.logs.text

    # An LLM provider that is down used to escape as an openai exception and
    # reach the caller as a bare "Internal Server Error" with a traceback in
    # the logs. It is a dependency outage, like Qdrant being down.
    @requires_qdrant
    def test_a_question_with_the_llm_down_returns_503(
            self, pipeline, monkeypatch):
        pipeline.workspace.install_samples("feat: import the corpus")
        assert pipeline.run() == 0

        def unreachable(prompt):
            raise llm.LLMUnreachable(
                "the LLM at http://llm.invalid/v1/ could not be reached "
                "(APIConnectionError): check LLM_ENDPOINT, LLM_MODEL and "
                "LLM_API_KEY")

        monkeypatch.setattr(retrieval.llm, "ask", unreachable)

        response = pipeline.client.post("/ask", json={"question": "layer?"})

        assert response.status_code == 503
        assert "LLM_ENDPOINT" in response.json()["detail"]
        assert "llm unreachable" in pipeline.logs.text
