"""Compatibility exports for the shared structured-output transport."""
from agent.structured_output import (
    StructuredGenerationError, extract_single_json_object, request_structured_generation,
    response_format, write_generation_artifacts, generate_with_artifacts,
)
# Keep existing patch targets compatible while the implementation is shared.
from agent.structured_output import time
