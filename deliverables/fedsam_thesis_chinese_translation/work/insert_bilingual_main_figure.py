"""Insert the approved main figure and concise captions into two DOCM manuscripts."""

from __future__ import annotations

import copy
import hashlib
import json
import sys
import zipfile
from pathlib import Path

from lxml import etree
from PIL import Image


W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
WP_NS = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
PIC_NS = "http://schemas.openxmlformats.org/drawingml/2006/picture"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
CT_NS = "http://schemas.openxmlformats.org/package/2006/content-types"

NS = {"w": W_NS, "r": R_NS, "wp": WP_NS, "a": A_NS, "pic": PIC_NS, "m": M_NS}
W = f"{{{W_NS}}}"
R = f"{{{R_NS}}}"
WP = f"{{{WP_NS}}}"
A = f"{{{A_NS}}}"
PIC = f"{{{PIC_NS}}}"
REL = f"{{{REL_NS}}}"
CT = f"{{{CT_NS}}}"

EXPECTED_ENGLISH_SHA256 = "e9ac80a6d5c27c2f35d293abca1b762d1ed2d724787c718ce42a96ac8f11493c"
EXPECTED_CHINESE_SHA256 = "b75d4d9b1a179590b1b7ea02ad85f677d8a9b98a0eb34c45c9b6ca5c9750252f"
EXPECTED_IMAGE_SHA256 = "753495250f82bcad0dedd2a31d3d20a47f12e60b01f7aac06f3e83b00fe6c9aa"

ENGLISH_PLACEHOLDER = "Placeholder for the full-width main figure in a two-column layout"
CHINESE_PLACEHOLDER = "ICASSP 双栏通栏主图预留位置"
ENGLISH_CAPTION = (
    "Fig. 1. One communication round and parameter-wise aggregation in FedSAM3-Hetero. "
    "The three client types optimize and upload modality-compatible parameter groups, which "
    "the server aggregates using parameter-wise U/R FedAvg; the right column illustrates the "
    "WT, TC, and ET segmentation outputs."
)
CHINESE_CAPTION = (
    "图 1. FedSAM3-Hetero 的单轮通信与逐参数聚合流程。三类客户端依据本地模态优化并上传相应参数组，"
    "服务器按 U/R 规则执行逐参数 FedAvg；右侧示意 WT、TC 和 ET 分割输出。"
)
ENGLISH_ALT_TEXT = (
    "FedSAM3-Hetero communication round with heterogeneous clients and parameter-wise aggregation."
)
CHINESE_ALT_TEXT = "FedSAM3-Hetero 单轮通信、异构客户端与逐参数聚合流程。"

MEDIA_PART = "word/media/fedsam3_main_figure.png"
MEDIA_TARGET = "media/fedsam3_main_figure.png"
CROP_BOTTOM_PX = 42
EMU_PER_TWIP = 635


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def body_paragraphs(root: etree._Element) -> list[etree._Element]:
    return root.xpath(".//w:body/w:p", namespaces=NS)


def paragraph_text(paragraph: etree._Element) -> str:
    return "".join(paragraph.xpath(".//w:t/text()", namespaces=NS))


def body_texts(root: etree._Element) -> list[str]:
    return [paragraph_text(paragraph) for paragraph in body_paragraphs(root)]


def table_values(root: etree._Element) -> list[list[list[str]]]:
    return [
        [
            [
                "".join(cell.xpath(".//w:t/text()", namespaces=NS))
                for cell in row.xpath("./w:tc", namespaces=NS)
            ]
            for row in table.xpath("./w:tr", namespaces=NS)
        ]
        for table in root.xpath(".//w:body/w:tbl", namespaces=NS)
    ]


def canonical_math(root: etree._Element) -> list[bytes]:
    return [
        etree.tostring(node, method="c14n", with_comments=True)
        for node in root.xpath(".//w:body//m:oMath", namespaces=NS)
    ]


def reference_entries(root: etree._Element, heading: str) -> list[str]:
    texts = body_texts(root)
    heading_index = texts.index(heading)
    return [text for text in texts[heading_index + 1:] if text]


def next_relationship_id(relationships: etree._Element) -> str:
    numeric_ids = []
    for relationship in relationships:
        value = relationship.get("Id", "")
        if value.startswith("rId") and value[3:].isdigit():
            numeric_ids.append(int(value[3:]))
    return f"rId{max(numeric_ids, default=0) + 1}"


def next_doc_property_id(root: etree._Element) -> int:
    ids = []
    for node in root.xpath(".//wp:docPr", namespaces=NS):
        value = node.get("id", "")
        if value.isdigit():
            ids.append(int(value))
    return max(ids, default=0) + 1


def page_usable_width_emu(root: etree._Element) -> int:
    section = root.find(".//w:body/w:sectPr", namespaces=NS)
    if section is None:
        raise ValueError("The manuscript has no body section properties")
    page_size = section.find("w:pgSz", namespaces=NS)
    margins = section.find("w:pgMar", namespaces=NS)
    if page_size is None or margins is None:
        raise ValueError("Page size or margins are missing")
    page_width = int(page_size.get(f"{W}w"))
    left = int(margins.get(f"{W}left"))
    right = int(margins.get(f"{W}right"))
    return (page_width - left - right) * EMU_PER_TWIP


def drawing_run(
    relationship_id: str,
    doc_property_id: int,
    width_emu: int,
    height_emu: int,
    crop_bottom: int,
    name: str,
    alt_text: str,
) -> etree._Element:
    run = etree.Element(
        f"{W}r",
        nsmap={"w": W_NS, "r": R_NS, "wp": WP_NS, "a": A_NS, "pic": PIC_NS},
    )
    run_properties = etree.SubElement(run, f"{W}rPr")
    etree.SubElement(run_properties, f"{W}noProof")
    drawing = etree.SubElement(run, f"{W}drawing")
    inline = etree.SubElement(
        drawing,
        f"{WP}inline",
        distT="0",
        distB="0",
        distL="0",
        distR="0",
    )
    etree.SubElement(inline, f"{WP}extent", cx=str(width_emu), cy=str(height_emu))
    etree.SubElement(inline, f"{WP}effectExtent", l="0", t="0", r="0", b="0")
    etree.SubElement(
        inline,
        f"{WP}docPr",
        id=str(doc_property_id),
        name=name,
        descr=alt_text,
    )
    frame_properties = etree.SubElement(inline, f"{WP}cNvGraphicFramePr")
    etree.SubElement(frame_properties, f"{A}graphicFrameLocks", noChangeAspect="1")
    graphic = etree.SubElement(inline, f"{A}graphic")
    graphic_data = etree.SubElement(
        graphic,
        f"{A}graphicData",
        uri="http://schemas.openxmlformats.org/drawingml/2006/picture",
    )
    picture = etree.SubElement(graphic_data, f"{PIC}pic")
    non_visual = etree.SubElement(picture, f"{PIC}nvPicPr")
    etree.SubElement(
        non_visual,
        f"{PIC}cNvPr",
        id="0",
        name="fedsam3_main_figure.png",
        descr=alt_text,
    )
    non_visual_picture_properties = etree.SubElement(non_visual, f"{PIC}cNvPicPr")
    etree.SubElement(non_visual_picture_properties, f"{A}picLocks", noChangeAspect="1")
    blip_fill = etree.SubElement(picture, f"{PIC}blipFill")
    etree.SubElement(blip_fill, f"{A}blip", {f"{R}embed": relationship_id}, cstate="print")
    etree.SubElement(blip_fill, f"{A}srcRect", b=str(crop_bottom))
    stretch = etree.SubElement(blip_fill, f"{A}stretch")
    etree.SubElement(stretch, f"{A}fillRect")
    shape_properties = etree.SubElement(picture, f"{PIC}spPr", bwMode="auto")
    transform = etree.SubElement(shape_properties, f"{A}xfrm")
    etree.SubElement(transform, f"{A}off", x="0", y="0")
    etree.SubElement(transform, f"{A}ext", cx=str(width_emu), cy=str(height_emu))
    geometry = etree.SubElement(shape_properties, f"{A}prstGeom", prst="rect")
    etree.SubElement(geometry, f"{A}avLst")
    return run


def replace_placeholder_with_figure(
    root: etree._Element,
    placeholder: str,
    caption: str,
    relationship_id: str,
    image_size: tuple[int, int],
    alt_text: str,
    figure_name: str,
) -> dict[str, int]:
    matches = [paragraph for paragraph in body_paragraphs(root) if paragraph_text(paragraph) == placeholder]
    if len(matches) != 1:
        raise ValueError(f"Expected one figure placeholder, found {len(matches)}")
    paragraph = matches[0]

    width_px, height_px = image_size
    cropped_height_px = height_px - CROP_BOTTOM_PX
    if cropped_height_px <= 0:
        raise ValueError("The requested crop removes the entire image")
    crop_bottom = round(CROP_BOTTOM_PX / height_px * 100000)
    width_emu = page_usable_width_emu(root)
    height_emu = round(width_emu * cropped_height_px / width_px)

    paragraph_properties = etree.Element(f"{W}pPr")
    etree.SubElement(paragraph_properties, f"{W}keepNext")
    etree.SubElement(paragraph_properties, f"{W}keepLines")
    etree.SubElement(
        paragraph_properties,
        f"{W}spacing",
        {f"{W}before": "120", f"{W}after": "0"},
    )
    etree.SubElement(paragraph_properties, f"{W}jc", {f"{W}val": "center"})
    for child in list(paragraph):
        paragraph.remove(child)
    paragraph.append(paragraph_properties)
    paragraph.append(
        drawing_run(
            relationship_id=relationship_id,
            doc_property_id=next_doc_property_id(root),
            width_emu=width_emu,
            height_emu=height_emu,
            crop_bottom=crop_bottom,
            name=figure_name,
            alt_text=alt_text,
        )
    )

    caption_paragraph = etree.Element(f"{W}p")
    caption_properties = etree.SubElement(caption_paragraph, f"{W}pPr")
    etree.SubElement(caption_properties, f"{W}pStyle", {f"{W}val": "25"})
    etree.SubElement(caption_properties, f"{W}keepLines")
    caption_run = etree.SubElement(caption_paragraph, f"{W}r")
    caption_text = etree.SubElement(caption_run, f"{W}t")
    caption_text.text = caption
    paragraph.addnext(caption_paragraph)

    return {
        "width_emu": width_emu,
        "height_emu": height_emu,
        "crop_bottom": crop_bottom,
        "cropped_height_px": cropped_height_px,
    }


def add_image_relationship(relationships: etree._Element, relationship_id: str) -> None:
    etree.SubElement(
        relationships,
        f"{REL}Relationship",
        Id=relationship_id,
        Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image",
        Target=MEDIA_TARGET,
    )


def add_png_content_type(content_types: etree._Element) -> None:
    png_defaults = [
        node for node in content_types.findall(f"{CT}Default")
        if node.get("Extension", "").lower() == "png"
    ]
    if png_defaults:
        if any(node.get("ContentType") != "image/png" for node in png_defaults):
            raise ValueError("The package has a conflicting PNG content type")
        return
    etree.SubElement(content_types, f"{CT}Default", Extension="png", ContentType="image/png")


def serialize(root: etree._Element) -> bytes:
    return etree.tostring(
        root,
        xml_declaration=True,
        encoding="UTF-8",
        standalone=True,
    )


def validate_output(
    source: Path,
    output: Path,
    source_root: etree._Element,
    expected_source_hash: str,
    image_hash: str,
    placeholder: str,
    caption: str,
    body_citation: str,
    reference_heading: str,
    crop_info: dict[str, int],
) -> dict[str, object]:
    if sha256(source) != expected_source_hash:
        raise ValueError("Source manuscript changed during authoring")

    with zipfile.ZipFile(source) as source_zip, zipfile.ZipFile(output) as output_zip:
        source_names = set(source_zip.namelist())
        output_names = set(output_zip.namelist())
        if output_names != source_names | {MEDIA_PART}:
            raise ValueError("Unexpected OOXML package inventory after figure insertion")
        changed_parts = sorted(
            name for name in source_names
            if source_zip.read(name) != output_zip.read(name)
        )
        expected_changed_parts = sorted([
            "[Content_Types].xml",
            "word/_rels/document.xml.rels",
            "word/document.xml",
        ])
        if changed_parts != expected_changed_parts:
            raise ValueError(f"Unexpected changed package parts: {changed_parts}")
        if hashlib.sha256(output_zip.read(MEDIA_PART)).hexdigest() != image_hash:
            raise ValueError("The embedded image differs from the approved source image")
        if "word/vbaProject.bin" in source_names:
            if source_zip.read("word/vbaProject.bin") != output_zip.read("word/vbaProject.bin"):
                raise ValueError("Macro project changed")
        output_root = etree.fromstring(output_zip.read("word/document.xml"))
        relationships = etree.fromstring(output_zip.read("word/_rels/document.xml.rels"))
        content_types = etree.fromstring(output_zip.read("[Content_Types].xml"))

    if table_values(output_root) != table_values(source_root):
        raise ValueError("Table content changed")
    if canonical_math(output_root) != canonical_math(source_root):
        raise ValueError("One or more mathematical formula objects changed")
    if len(body_paragraphs(output_root)) != len(body_paragraphs(source_root)) + 1:
        raise ValueError("Unexpected body paragraph count")

    source_texts = body_texts(source_root)
    output_texts = body_texts(output_root)
    expected_texts = source_texts.copy()
    placeholder_index = expected_texts.index(placeholder)
    expected_texts[placeholder_index] = ""
    expected_texts.insert(placeholder_index + 1, caption)
    if output_texts != expected_texts:
        raise ValueError("Text outside the placeholder/caption insertion changed")
    if placeholder in output_texts:
        raise ValueError("Figure placeholder remains in the manuscript")

    paragraphs = body_paragraphs(output_root)
    drawing_paragraphs = [paragraph for paragraph in paragraphs if paragraph.xpath(".//w:drawing", namespaces=NS)]
    if len(drawing_paragraphs) != 1:
        raise ValueError(f"Expected one inline figure, found {len(drawing_paragraphs)}")
    figure_paragraph = drawing_paragraphs[0]
    figure_index = paragraphs.index(figure_paragraph)
    if body_citation not in paragraph_text(paragraphs[figure_index - 1]):
        raise ValueError("The body does not cite Figure 1 immediately before the figure")
    if paragraph_text(paragraphs[figure_index + 1]) != caption:
        raise ValueError("The caption is not immediately after the figure")
    if paragraphs[figure_index + 1].xpath("./w:pPr/w:pStyle/@w:val", namespaces=NS) != ["25"]:
        raise ValueError("The figure caption does not use the manuscript figure-caption style")
    if not figure_paragraph.xpath("./w:pPr/w:keepNext", namespaces=NS):
        raise ValueError("The figure paragraph is not kept with its caption")
    if output_root.xpath(".//wp:anchor", namespaces=NS):
        raise ValueError("The figure was inserted as a floating object")
    if len(output_root.xpath(".//wp:inline", namespaces=NS)) != 1:
        raise ValueError("The figure was not inserted as exactly one inline object")

    extent = output_root.xpath(".//wp:inline/wp:extent", namespaces=NS)[0]
    if int(extent.get("cx")) != crop_info["width_emu"] or int(extent.get("cy")) != crop_info["height_emu"]:
        raise ValueError("The inserted figure extent is incorrect")
    source_rect = output_root.xpath(".//a:srcRect", namespaces=NS)[0]
    if int(source_rect.get("b")) != crop_info["crop_bottom"]:
        raise ValueError("The approved bottom crop was not applied")
    if not output_root.xpath(".//wp:docPr[string-length(@descr) > 0]", namespaces=NS):
        raise ValueError("The figure is missing alternative text")

    image_relationships = [
        relationship for relationship in relationships
        if relationship.get("Type", "").endswith("/image") and relationship.get("Target") == MEDIA_TARGET
    ]
    if len(image_relationships) != 1:
        raise ValueError("The figure image relationship is missing or duplicated")
    png_defaults = [
        node for node in content_types.findall(f"{CT}Default")
        if node.get("Extension", "").lower() == "png" and node.get("ContentType") == "image/png"
    ]
    if len(png_defaults) != 1:
        raise ValueError("The PNG content type is missing or duplicated")

    references = reference_entries(output_root, reference_heading)
    if len(references) != 25:
        raise ValueError(f"Expected 25 references, found {len(references)}")

    return {
        "source": str(source),
        "source_sha256": expected_source_hash,
        "output": str(output),
        "output_sha256": sha256(output),
        "changed_package_parts": changed_parts,
        "added_package_part": MEDIA_PART,
        "embedded_image_sha256": image_hash,
        "inline_figure_count": 1,
        "floating_figure_count": 0,
        "figure_width_inches": round(crop_info["width_emu"] / 914400, 3),
        "figure_height_inches": round(crop_info["height_emu"] / 914400, 3),
        "bottom_crop_pixels": CROP_BOTTOM_PX,
        "caption_style": "figurecaption (style 25)",
        "preserved_math_objects": len(canonical_math(output_root)),
        "preserved_tables": len(table_values(output_root)),
        "preserved_references": len(references),
        "preserved_macro_project": True,
        "structural_validation": "passed",
    }


def write_staging_output(
    source: Path,
    staging: Path,
    image_bytes: bytes,
    image_size: tuple[int, int],
    expected_source_hash: str,
    placeholder: str,
    caption: str,
    alt_text: str,
    figure_name: str,
) -> tuple[etree._Element, dict[str, int]]:
    if sha256(source) != expected_source_hash:
        raise ValueError(f"The selected source does not match the approved manuscript: {source}")
    write_path = staging
    if staging.exists():
        with zipfile.ZipFile(staging) as existing_zip:
            if MEDIA_PART not in existing_zip.namelist():
                raise FileExistsError(f"Existing staging file is not owned by this task: {staging}")
            existing_image_hash = hashlib.sha256(existing_zip.read(MEDIA_PART)).hexdigest()
            if existing_image_hash != EXPECTED_IMAGE_SHA256:
                raise FileExistsError(f"Existing staging file contains a different image: {staging}")
        write_path = staging.with_name(f"{staging.stem}.rebuild{staging.suffix}")
        if write_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing rebuild output: {write_path}")

    with zipfile.ZipFile(source) as source_zip:
        records = [(copy.copy(info), source_zip.read(info.filename)) for info in source_zip.infolist()]
    payloads = {info.filename: payload for info, payload in records}
    source_root = etree.fromstring(payloads["word/document.xml"])
    output_root = copy.deepcopy(source_root)
    relationships = etree.fromstring(payloads["word/_rels/document.xml.rels"])
    content_types = etree.fromstring(payloads["[Content_Types].xml"])

    relationship_id = next_relationship_id(relationships)
    crop_info = replace_placeholder_with_figure(
        root=output_root,
        placeholder=placeholder,
        caption=caption,
        relationship_id=relationship_id,
        image_size=image_size,
        alt_text=alt_text,
        figure_name=figure_name,
    )
    add_image_relationship(relationships, relationship_id)
    add_png_content_type(content_types)

    payloads["word/document.xml"] = serialize(output_root)
    payloads["word/_rels/document.xml.rels"] = serialize(relationships)
    payloads["[Content_Types].xml"] = serialize(content_types)

    staging.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(write_path, "w") as output_zip:
        for info, original_payload in records:
            output_zip.writestr(info, payloads.get(info.filename, original_payload))
        media_info = zipfile.ZipInfo(MEDIA_PART, date_time=records[0][0].date_time)
        media_info.compress_type = zipfile.ZIP_DEFLATED
        media_info.external_attr = 0o600 << 16
        output_zip.writestr(media_info, image_bytes)
    if write_path != staging:
        write_path.replace(staging)

    return source_root, crop_info


def build_pair(
    english_source: Path,
    chinese_source: Path,
    image_path: Path,
    english_output: Path,
    chinese_output: Path,
) -> dict[str, object]:
    if sha256(image_path) != EXPECTED_IMAGE_SHA256:
        raise ValueError("The selected image does not match the approved figure")
    if english_output.exists() or chinese_output.exists():
        raise FileExistsError("Refusing to overwrite an existing final manuscript")

    image_bytes = image_path.read_bytes()
    with Image.open(image_path) as image:
        image_size = image.size
    english_staging = english_output.with_name(f"{english_output.stem}.next{english_output.suffix}")
    chinese_staging = chinese_output.with_name(f"{chinese_output.stem}.next{chinese_output.suffix}")

    english_source_root, english_crop = write_staging_output(
        english_source,
        english_staging,
        image_bytes,
        image_size,
        EXPECTED_ENGLISH_SHA256,
        ENGLISH_PLACEHOLDER,
        ENGLISH_CAPTION,
        ENGLISH_ALT_TEXT,
        "Figure 1",
    )
    chinese_source_root, chinese_crop = write_staging_output(
        chinese_source,
        chinese_staging,
        image_bytes,
        image_size,
        EXPECTED_CHINESE_SHA256,
        CHINESE_PLACEHOLDER,
        CHINESE_CAPTION,
        CHINESE_ALT_TEXT,
        "图 1",
    )

    english_report = validate_output(
        english_source,
        english_staging,
        english_source_root,
        EXPECTED_ENGLISH_SHA256,
        EXPECTED_IMAGE_SHA256,
        ENGLISH_PLACEHOLDER,
        ENGLISH_CAPTION,
        "Figure 1",
        "References",
        english_crop,
    )
    chinese_report = validate_output(
        chinese_source,
        chinese_staging,
        chinese_source_root,
        EXPECTED_CHINESE_SHA256,
        EXPECTED_IMAGE_SHA256,
        CHINESE_PLACEHOLDER,
        CHINESE_CAPTION,
        "图 1",
        "参考文献",
        chinese_crop,
    )

    with zipfile.ZipFile(english_staging) as english_zip, zipfile.ZipFile(chinese_staging) as chinese_zip:
        english_root = etree.fromstring(english_zip.read("word/document.xml"))
        chinese_root = etree.fromstring(chinese_zip.read("word/document.xml"))
        if english_zip.read(MEDIA_PART) != chinese_zip.read(MEDIA_PART):
            raise ValueError("The two manuscripts do not embed the same figure bytes")
    if reference_entries(english_root, "References") != reference_entries(chinese_root, "参考文献"):
        raise ValueError("The English and Chinese bibliographies diverged")
    if english_crop != chinese_crop:
        raise ValueError("The two manuscripts use different figure geometry or crop settings")

    english_staging.replace(english_output)
    chinese_staging.replace(chinese_output)
    english_report["output"] = str(english_output)
    english_report["output_sha256"] = sha256(english_output)
    chinese_report["output"] = str(chinese_output)
    chinese_report["output_sha256"] = sha256(chinese_output)

    return {
        "image_source": str(image_path),
        "image_sha256": EXPECTED_IMAGE_SHA256,
        "same_embedded_image_and_geometry": True,
        "bibliographies_match": True,
        "english": english_report,
        "chinese": chinese_report,
    }


if __name__ == "__main__":
    if len(sys.argv) != 6:
        raise SystemExit(
            "Usage: insert_bilingual_main_figure.py "
            "EN_SOURCE.docm ZH_SOURCE.docm FIGURE.png EN_OUTPUT.docm ZH_OUTPUT.docm"
        )
    report = build_pair(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        Path(sys.argv[3]),
        Path(sys.argv[4]),
        Path(sys.argv[5]),
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
