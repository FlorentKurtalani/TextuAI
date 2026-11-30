"""TextuAI v3.0 Untouchable Core Converter (`core/`). Zero AI dependencies."""

from __future__ import annotations

from core.clean import clean_document
from core.export import SUPPORTED_OUTPUT_FORMATS, export_document
from core.ingest import SUPPORTED_INPUT_EXTENSIONS, ingest_file
from core.ir import Block, CleanStats, ConversionCancelled, DocumentIR, Metadata, normalize_text
from core.pipeline import CoreConversionResult, convert_file

__all__ = [
    "Block",
    "CleanStats",
    "ConversionCancelled",
    "CoreConversionResult",
    "DocumentIR",
    "Metadata",
    "SUPPORTED_INPUT_EXTENSIONS",
    "SUPPORTED_OUTPUT_FORMATS",
    "clean_document",
    "convert_file",
    "export_document",
    "ingest_file",
    "normalize_text",
]
