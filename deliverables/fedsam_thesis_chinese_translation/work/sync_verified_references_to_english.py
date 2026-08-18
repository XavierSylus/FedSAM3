"""Synchronize the verified bibliography and claim citations to the English DOCM."""

from __future__ import annotations

import copy
import json
import re
import sys
import zipfile
from pathlib import Path

from lxml import etree

from add_verified_references_and_citations import (
    NEW_REFERENCE,
    NS,
    REFERENCE_REPLACEMENTS,
    all_body_text,
    body_paragraphs,
    canonical_math,
    cited_reference_numbers,
    paragraph_text,
    replace_exact_paragraph,
    replace_span_in_text_nodes,
    sha256,
    table_values,
)


EXPECTED_SOURCE_SHA256 = "8bcdd4a1d2ba23c58a789d170cf83843d4f5887c0d98673f3559ecac3b9de8e7"

BODY_REPLACEMENTS = {
    (
        "Federated foundation models for medical segmentation [17], multimodal contrastive "
        "representation learning and surveys [18, 19], and arbitrary missing-modality methods [20, 21]"
    ): (
        "Federated foundation models for medical segmentation [17], heterogeneous annotation "
        "completeness [25], multimodal contrastive representation learning and surveys [18, 19], "
        "and arbitrary missing-modality methods [20, 21]"
    ),
    (
        "FedSAM3-Hetero integrates SAM3 without replacing the original encoder or its geometric "
        "encoding logic."
    ): (
        "FedSAM3-Hetero integrates SAM3 without replacing the original encoder or its geometric "
        "encoding logic [9,10]."
    ),
    "They also compute the CREAM representation loss and an explicit text-alignment loss":
        "They also compute the CREAM representation loss [18] and an explicit text-alignment loss",
    "All active clients remain in the sample-size-weighted denominator:":
        "All active clients remain in the sample-size-weighted denominator [12]:",
    "FedProx changes neither the task loss in equation (2)":
        "FedProx [13] changes neither the task loss in equation (2)",
    "The code-aligned 2 × 2 main experiment uses the heterogeneous BraTS 2020 split [22, 23].":
        "The code-aligned 2 × 2 main experiment uses a heterogeneous split constructed from "
        "BraTS 2020 and its paired text resource [22–24].",
    "enhancing tumor (ET) regions.": "enhancing tumor (ET) regions [22,23].",
}

REQUIRED_CLAIM_CITATIONS = [
    "heterogeneous annotation completeness [25]",
    "geometric encoding logic [9,10]",
    "CREAM representation loss [18]",
    "sample-size-weighted denominator [12]",
    "FedProx [13] changes neither",
    "paired text resource [22–24]",
    "enhancing tumor (ET) regions [22,23]",
    "Placeholder for the full-width main figure in a two-column layout",
]


def reference_paragraphs(root: etree._Element) -> list[etree._Element]:
    paragraphs = body_paragraphs(root)
    heading_index = next(
        index for index, paragraph in enumerate(paragraphs)
        if paragraph_text(paragraph) == "References"
    )
    return [paragraph for paragraph in paragraphs[heading_index + 1:] if paragraph_text(paragraph)]


def reference_entries(root: etree._Element) -> list[str]:
    return [paragraph_text(paragraph) for paragraph in reference_paragraphs(root)]


def apply_body_replacements(root: etree._Element) -> None:
    for old, new in BODY_REPLACEMENTS.items():
        matches = [paragraph for paragraph in body_paragraphs(root) if old in paragraph_text(paragraph)]
        if len(matches) != 1:
            raise ValueError(f"Expected one body match for {old!r}, found {len(matches)}")
        replace_span_in_text_nodes(matches[0], old, new)


def apply_reference_replacements(root: etree._Element) -> etree._Element:
    references = reference_paragraphs(root)
    if len(references) != 24:
        raise ValueError(f"Expected 24 source references, found {len(references)}")
    for old, new in REFERENCE_REPLACEMENTS.items():
        matches = [paragraph for paragraph in references if paragraph_text(paragraph) == old]
        if len(matches) != 1:
            raise ValueError(f"Expected one reference match for {old[:60]!r}, found {len(matches)}")
        replace_exact_paragraph(matches[0], new)
    return references[-1]


def append_reference(last_reference: etree._Element) -> None:
    new_paragraph = copy.deepcopy(last_reference)
    replace_exact_paragraph(new_paragraph, NEW_REFERENCE)
    last_reference.addnext(new_paragraph)


def recent_reference_count(references: list[str]) -> int:
    return sum(bool(re.search(r"\((2024|2025|2026)\)", item)) for item in references)


def validate(source: Path, output: Path, source_root: etree._Element) -> dict[str, object]:
    if sha256(source) != EXPECTED_SOURCE_SHA256:
        raise ValueError("Source manuscript changed during authoring")

    with zipfile.ZipFile(source) as source_zip, zipfile.ZipFile(output) as output_zip:
        if set(source_zip.namelist()) != set(output_zip.namelist()):
            raise ValueError("OOXML package inventory changed")
        changed_parts = [
            name for name in source_zip.namelist()
            if source_zip.read(name) != output_zip.read(name)
        ]
        if changed_parts != ["word/document.xml"]:
            raise ValueError(f"Unexpected changed package parts: {changed_parts}")
        if "word/vbaProject.bin" in source_zip.namelist():
            if source_zip.read("word/vbaProject.bin") != output_zip.read("word/vbaProject.bin"):
                raise ValueError("Macro project changed")
        output_root = etree.fromstring(output_zip.read("word/document.xml"))

    source_section = source_root.find(".//w:body/w:sectPr", namespaces=NS)
    output_section = output_root.find(".//w:body/w:sectPr", namespaces=NS)
    if etree.tostring(source_section, method="c14n") != etree.tostring(output_section, method="c14n"):
        raise ValueError("Section/page geometry changed")
    if table_values(output_root) != table_values(source_root):
        raise ValueError("Table content changed")
    if canonical_math(output_root) != canonical_math(source_root):
        raise ValueError("One or more mathematical formula objects changed")
    if len(body_paragraphs(output_root)) != len(body_paragraphs(source_root)) + 1:
        raise ValueError("Unexpected body paragraph count")

    references = reference_entries(output_root)
    if len(references) != 25:
        raise ValueError(f"Expected 25 references, found {len(references)}")
    if references[-1] != NEW_REFERENCE:
        raise ValueError("FedIA was not added as reference 25")
    if any("A comprehensive survey on multimodal federated learning" in item for item in references):
        raise ValueError("The unverified ACM survey entry remains")
    if not any("Multimodal federated learning: Concept, methods" in item for item in references):
        raise ValueError("The verified 2024 multimodal federated learning survey is missing")
    if not any("Mei, J., Li, X." in item and "TransUNet" in item for item in references):
        raise ValueError("The corrected TransUNet author list is missing")

    main_text = all_body_text(output_root)
    uncited = sorted(set(range(1, 26)) - cited_reference_numbers(main_text))
    if uncited:
        raise ValueError(f"Reference citation coverage is incomplete: {uncited}")
    missing = [item for item in REQUIRED_CLAIM_CITATIONS if item not in main_text]
    if missing:
        raise ValueError(f"Required claim-level citations are missing: {missing}")

    recent_count = recent_reference_count(references)
    if recent_count != 15:
        raise ValueError(f"Expected 15 references from 2024-2026, found {recent_count}")
    if len(canonical_math(output_root)) != 22:
        raise ValueError("Unexpected mathematical formula count")
    if len(table_values(output_root)) != 3:
        raise ValueError("Unexpected table count")

    return {
        "source": str(source),
        "source_sha256": EXPECTED_SOURCE_SHA256,
        "output": str(output),
        "output_sha256": sha256(output),
        "changed_package_parts": changed_parts,
        "preserved_macro_project": "word/vbaProject.bin" in zipfile.ZipFile(source).namelist(),
        "preserved_math_objects": len(canonical_math(output_root)),
        "preserved_tables": len(table_values(output_root)),
        "reference_count": len(references),
        "recent_reference_count_2024_2026": recent_count,
        "citation_coverage": "1-25",
        "body_citation_edits": len(BODY_REPLACEMENTS),
        "reference_metadata_edits": len(REFERENCE_REPLACEMENTS),
        "structural_validation": "passed",
    }


def build(source: Path, output: Path) -> dict[str, object]:
    if sha256(source) != EXPECTED_SOURCE_SHA256:
        raise ValueError("The selected source does not match the approved manuscript")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")

    with zipfile.ZipFile(source) as source_zip:
        records = [(copy.copy(info), source_zip.read(info.filename)) for info in source_zip.infolist()]
    payloads = {info.filename: payload for info, payload in records}
    source_root = etree.fromstring(payloads["word/document.xml"])
    output_root = copy.deepcopy(source_root)

    apply_body_replacements(output_root)
    append_reference(apply_reference_replacements(output_root))
    payloads["word/document.xml"] = etree.tostring(
        output_root,
        xml_declaration=True,
        encoding="UTF-8",
        standalone=True,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(f"{output.stem}.next{output.suffix}")
    if staging.exists():
        raise FileExistsError(f"Refusing to overwrite existing staging output: {staging}")
    with zipfile.ZipFile(staging, "w") as output_zip:
        for info, original_payload in records:
            payload = payloads[info.filename]
            output_zip.writestr(info, payload if info.filename == "word/document.xml" else original_payload)

    report = validate(source, staging, source_root)
    staging.replace(output)
    report["output"] = str(output)
    report["output_sha256"] = sha256(output)
    return report


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: sync_verified_references_to_english.py SOURCE.docm OUTPUT.docm")
    result = build(Path(sys.argv[1]), Path(sys.argv[2]))
    print(json.dumps(result, ensure_ascii=False, indent=2))
