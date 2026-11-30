"""DocuMate-AI — Intelligent, on-device PDF analysis chatbot.

Built with LangChain and Ollama, providing private, scalable document
intelligence through semantic caching and pinpoint citations.
"""

from __future__ import annotations

import os
import sys

# Ensure ChromaDB telemetry is disabled and Windows App Control policy does not
# fail on gRPC cygrpc DLL when ChromaDB unconditionally imports OpenTelemetry.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

if "opentelemetry.exporter.otlp.proto.grpc.trace_exporter" not in sys.modules:
    try:
        import opentelemetry.exporter.otlp.proto.grpc.trace_exporter  # noqa: F401
    except Exception:
        from unittest.mock import MagicMock

        sys.modules["opentelemetry.exporter.otlp.proto.grpc.trace_exporter"] = MagicMock()

__version__ = "1.0.0"

