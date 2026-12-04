# =============================================================================
# Genie Voice Agent - convenience targets.
# Run from the project root: `make mac-setup`, `make mac-start`, etc.
# =============================================================================

SHELL := /bin/bash

.PHONY: help mac-setup mac-start mac-stop mac-logs \
	pi-setup pi-run pi-test \
	test-whisper test-kokoro test-a2a test-pipeline \
	zip clean

help:
	@echo "Genie Voice Agent - make targets"
	@echo ""
	@echo "  Mac host:"
	@echo "    mac-setup    create .venv_mac, install mlx-whisper + mlx-audio + deps"
	@echo "    mac-start    launch onit a2a, whisper_server, kokoro_server"
	@echo "    mac-stop     kill all three"
	@echo "    mac-logs     tail the combined log"
	@echo ""
	@echo "  Raspberry Pi (Genie):"
	@echo "    pi-setup     create .venv_genie, install sounddevice + silero-vad + deps"
	@echo "    pi-run       start the Genie full-duplex loop"
	@echo ""
	@echo "  Tests (must have the relevant venv active):"
	@echo "    test-whisper standalone STT round-trip"
	@echo "    test-kokoro   standalone TTS round-trip"
	@echo "    test-a2a      standalone OnIt A2A round-trip"
	@echo "    test-pipeline end-to-end synthetic transcript"
	@echo ""
	@echo "  Packaging:"
	@echo "    zip           build genie-voice-agent.zip"
	@echo "    clean         remove venvs, logs, caches"

mac-setup:
	cd mac && ./venv_setup.sh

mac-spacy-stub:
	cd mac && ./install_spacy_stub.sh

mac-start:
	cd mac && ./start_all.sh

mac-stop:
	cd mac && ./stop_all.sh

mac-logs:
	tail -F mac/logs/*.log

pi-setup:
	cd genie && ./venv_setup.sh

pi-run:
	cd genie && ./run.sh

test-whisper:
	./scripts/test_whisper.sh

test-kokoro:
	./scripts/test_kokoro.sh

test-a2a:
	./scripts/test_a2a.sh

test-pipeline:
	./scripts/test_pipeline.sh

zip:
	cd .. && zip -r genie-voice-agent.zip genie-voice-agent \
	-x 'genie-voice-agent/.venv_mac/*' \
	'genie-voice-agent/.venv_genie/*' \
	'genie-voice-agent/mac/logs/*' \
	'genie-voice-agent/**/__pycache__/*' \
	'genie-voice-agent/.git/*'

clean:
	rm -rf mac/.venv_mac genie/.venv_genie mac/logs
	find . -type d -name __pycache__ -exec rm -rf {} +
