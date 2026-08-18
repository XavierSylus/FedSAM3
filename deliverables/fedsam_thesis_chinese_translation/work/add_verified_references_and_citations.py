"""Add verified references and claim-level citations to the Chinese DOCM manuscript."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

from lxml import etree


W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
XML_NS = "http://www.w3.org/XML/1998/namespace"
NS = {"w": W_NS, "m": M_NS}
W = f"{{{W_NS}}}"

EXPECTED_SOURCE_SHA256 = "5eada88c00f823cd7340cf33a7f12801f6465b1b73622ec43371e24a918681af"

BODY_REPLACEMENTS = {
    "联邦平均与异构优化研究分别关注通信效率、局部漂移、控制变量、特征偏移和服务器自适应[11–16]；面向医学分割的联邦基础模型[17]、多模态对比表征与综述[18, 19]以及任意缺失模态方法[20, 21]进一步扩展了可协作的数据形态。BraTS 及其衍生资源为脑肿瘤分割与图文建模提供了实验基础[22–24]。但这些研究尚未直接回答一个实现层问题：当客户端未优化某参数时，它是否仍应进入该参数的聚合分母，以及模态白名单应作用于上传还是上传后的聚合资格。":
        "联邦平均与异构优化研究分别关注通信效率、局部漂移、控制变量、特征偏移和服务器自适应[11–16]；面向医学分割的联邦基础模型[17]、标注完整性异质性[25]、多模态对比表征与综述[18, 19]以及任意缺失模态方法[20, 21]进一步扩展了可协作的数据形态。BraTS 及其衍生资源为脑肿瘤分割与图文建模提供了实验基础[22–24]。但这些研究尚未直接回答一个实现层问题：当客户端未优化某参数时，它是否仍应进入该参数的聚合分母，以及模态白名单应作用于上传还是上传后的聚合资格。",
    "模型以 SAM3 集成为基础，不替换原始编码器及其几何编码逻辑。":
        "模型以 SAM3 集成为基础，不替换原始编码器及其几何编码逻辑[9,10]。",
    "CREAM 表征损失和显式文本对齐损失":
        "CREAM 表征损失[18]和显式文本对齐损失",
    "聚合时，全部活跃客户端均保留在样本数加权分母中：":
        "聚合时，全部活跃客户端均保留在样本数加权分母中[12]：",
    "FedProx 不改变式（2）的任务损失":
        "FedProx[13] 不改变式（2）的任务损失",
    "代码对齐的 2×2 主实验采用 BraTS 2020 异构划分[22, 23]：":
        "代码对齐的 2×2 主实验采用由 BraTS 2020 及其配对文本资源构建的异构划分[22–24]：",
    "增强肿瘤（ET）区域。":
        "增强肿瘤（ET）区域[22,23]。",
}

REFERENCE_REPLACEMENTS = {
    "Li, L., Tang, D., Chu, X., Yang, X., Yu, F.: ReSeg-UNet: A Reconstruction-Guided Optimization Framework for Enhanced Medical Image Segmentation. In: Medical Image Computing and Computer Assisted Intervention -- MICCAI 2025, LNCS, vol. 15962, pp. 544-554. Springer Nature Switzerland (2025).":
        "Li, L., Tang, D., Chu, X., Yang, X., Yu, F.: ReSeg-UNet: A Reconstruction-Guided Optimization Framework for Enhanced Medical Image Segmentation. In: Medical Image Computing and Computer Assisted Intervention -- MICCAI 2025, LNCS, vol. 15962, pp. 544-554. Springer Nature Switzerland (2025). doi:10.1007/978-3-032-04947-6_52.",
    "Yao, H., Xiong, H., Liu, D., Shen, H., Berkovsky, S.: BraTS-UMamba: Adaptive Mamba UNet with Dual-Band Frequency based Feature Enhancement for Brain Tumor Segmentation. In: Medical Image Computing and Computer Assisted Intervention -- MICCAI 2025, LNCS, vol. 15975, pp. 98-107. Springer Nature Switzerland (2025).":
        "Yao, H., Xiong, H., Liu, D., Shen, H., Berkovsky, S.: BraTS-UMamba: Adaptive Mamba UNet with Dual-Band Frequency based Feature Enhancement for Brain Tumor Segmentation. In: Medical Image Computing and Computer Assisted Intervention -- MICCAI 2025, LNCS, vol. 15975, pp. 98-107. Springer Nature Switzerland (2025). doi:10.1007/978-3-032-05325-1_10.",
    "Kim, J., Jin, S., Noh, Y., Moon, H., Lee, M., Noh, W.: Hybrid Local-Window-Attention-Assisted U-Net Model for Multimodal Medical-Image Segmentation. In: Medical Image Computing and Computer Assisted Intervention -- MICCAI 2025, LNCS, vol. 15961, pp. 229-238. Springer Nature Switzerland (2025).":
        "Kim, J., Jin, S., Noh, Y., Moon, H., Lee, M., Noh, W.: Hybrid Local-Window-Attention-Assisted U-Net Model for Multimodal Medical-Image Segmentation. In: Medical Image Computing and Computer Assisted Intervention -- MICCAI 2025, LNCS, vol. 15961, pp. 229-238. Springer Nature Switzerland (2025). doi:10.1007/978-3-032-04937-7_22.",
    "Isensee, F., Jaeger, P.F., Kohl, S.A.A., Petersen, J., Maier-Hein, K.H.: nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. Nat. Methods 18, 203-211 (2021).":
        "Isensee, F., Jaeger, P.F., Kohl, S.A.A., Petersen, J., Maier-Hein, K.H.: nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. Nat. Methods 18, 203-211 (2021). doi:10.1038/s41592-020-01008-z.",
    "Chen, J., Lu, Y., Yu, Q., Luo, X., Adeli, E., Wang, Y., Lu, L., Yuille, A.L., Zhou, Y.: TransUNet: Rethinking the U-Net architecture design for medical image segmentation through the lens of transformers. Med. Image Anal. 97, 103280 (2024).":
        "Chen, J., Mei, J., Li, X., Lu, Y., Yu, Q., Wei, Q., Luo, X., Xie, Y., Adeli, E., Wang, Y., Lungren, M.P., Zhang, S., Xing, L., Lu, L., Yuille, A.L., Zhou, Y.: TransUNet: Rethinking the U-Net architecture design for medical image segmentation through the lens of transformers. Med. Image Anal. 97, 103280 (2024). doi:10.1016/j.media.2024.103280.",
    "Ravi, N., Gabeur, V., Hu, Y.-T., Hu, R., Ryali, C., Ma, T., Khedr, H., Rädle, R., Rolland, C., Gustafson, L., Mintun, E., Pan, J., Alwala, K.V., Carion, N., Wu, C.-Y., Girshick, R., Dollar, P., Feichtenhofer, C.: SAM 2: Segment Anything in Images and Videos. In: International Conference on Learning Representations (2025).":
        "Ravi, N., Gabeur, V., Hu, Y.-T., Hu, R., Ryali, C., Ma, T., Khedr, H., Rädle, R., Rolland, C., Gustafson, L., Mintun, E., Pan, J., Alwala, K.V., Carion, N., Wu, C.-Y., Girshick, R., Dollár, P., Feichtenhofer, C.: SAM 2: Segment Anything in Images and Videos. In: International Conference on Learning Representations (2025). https://openreview.net/forum?id=Ha6RTeWMd0.",
    "Ma, J., He, Y., Li, F., Han, L., You, C., Wang, B.: Segment anything in medical images. Nat. Commun. 15, 654 (2024).":
        "Ma, J., He, Y., Li, F., Han, L., You, C., Wang, B.: Segment anything in medical images. Nat. Commun. 15, 654 (2024). doi:10.1038/s41467-024-44824-z.",
    "Yuan, R., Zhou, L., Xu, J., Li, Q., Chen, M., Zhang, Y., Feng, R., Zhang, T., Gao, S.: TGSAM-2: Text-Guided Medical Image Segmentation using Segment Anything Model 2. In: Medical Image Computing and Computer Assisted Intervention -- MICCAI 2025, LNCS, vol. 15969, pp. 565-574. Springer Nature Switzerland (2025).":
        "Yuan, R., Zhou, L., Xu, J., Li, Q., Chen, M., Zhang, Y., Feng, R., Zhang, T., Gao, S.: TGSAM-2: Text-Guided Medical Image Segmentation using Segment Anything Model 2. In: Medical Image Computing and Computer Assisted Intervention -- MICCAI 2025, LNCS, vol. 15969, pp. 565-574. Springer Nature Switzerland (2025). doi:10.1007/978-3-032-05127-1_54.",
    "Carion, N., Gustafson, L., Hu, Y.-T., Debnath, S., Hu, R., Suris Coll-Vinent, D., Ryali, C., Alwala, K.V., Khedr, H., Huang, A., Lei, J., Ma, T., Guo, B., Kalla, A., Marks, M., Greer, J., Wang, M., Sun, P., Rädle, R., Afouras, T., et al.: SAM3: Segment Anything with Concepts. In: International Conference on Learning Representations (ICLR), OpenReview.net (2026). arXiv:2511.16719. ":
        "Carion, N., Gustafson, L., Hu, Y.-T., Debnath, S., Hu, R., Suris Coll-Vinent, D., Ryali, C., Alwala, K.V., Khedr, H., Huang, A., Lei, J., Ma, T., Guo, B., Kalla, A., Marks, M., Greer, J., Wang, M., Sun, P., Rädle, R., Afouras, T., et al.: SAM 3: Segment Anything with Concepts. In: International Conference on Learning Representations (2026). https://openreview.net/forum?id=r35clVtGzw; arXiv:2511.16719.",
    "Chen, T., Cao, R., Yu, X., Zhu, L., Ding, C., Ji, D., Chen, C., Zhu, Q., Xu, C., Mao, P., Zang, Y.: SAM3-Adapter: Efficient adaptation of Segment Anything 3 for camouflage object segmentation, shadow detection, and medical image segmentation. arXiv preprint arXiv:2511.19425 (2025).":
        "Chen, T., Cao, R., Yu, X., Zhu, L., Ding, C., Ji, D., Chen, C., Zhu, Q., Xu, C., Mao, P., Zang, Y.: SAM3-Adapter: Efficient Adaptation of Segment Anything 3 for Camouflage Object Segmentation, Shadow Detection, and Medical Image Segmentation. arXiv:2511.19425 (2025).",
    "Kairouz, P., McMahan, H.B., Avent, B., Bellet, A., Bennis, M., Bhagoji, A.N., Bonawitz, K., Charles, Z., Cormode, G., Cummings, R., et al.: Advances and open problems in federated learning. Found. Trends Mach. Learn. 14(1-2), 1-210 (2021).":
        "Kairouz, P., McMahan, H.B., Avent, B., Bellet, A., Bennis, M., Bhagoji, A.N., Bonawitz, K., Charles, Z., Cormode, G., Cummings, R., et al.: Advances and open problems in federated learning. Found. Trends Mach. Learn. 14(1-2), 1-210 (2021). doi:10.1561/2200000083.",
    "McMahan, H.B., Moore, E., Ramage, D., Hampson, S., y Arcas, B.A.: Communication-efficient learning of deep networks from decentralized data. In: AISTATS 2017, PMLR, vol. 54, pp. 1273-1282 (2017).":
        "McMahan, H.B., Moore, E., Ramage, D., Hampson, S., Agüera y Arcas, B.: Communication-efficient learning of deep networks from decentralized data. In: AISTATS 2017, PMLR, vol. 54, pp. 1273-1282 (2017). https://proceedings.mlr.press/v54/mcmahan17a.html.",
    "Li, T., Sahu, A.K., Zaheer, M., Sanjabi, M., Talwalkar, A., Smith, V.: Federated optimization in heterogeneous networks. In: MLSys 2020 (2020).":
        "Li, T., Sahu, A.K., Zaheer, M., Sanjabi, M., Talwalkar, A., Smith, V.: Federated optimization in heterogeneous networks. Proc. Mach. Learn. Syst. 2, 429-450 (2020).",
    "Karimireddy, S.P., Kale, S., Mohri, M., Reddi, S.J., Stich, S., Suresh, A.T.: SCAFFOLD: Stochastic controlled averaging for federated learning. In: ICML 2020, PMLR, vol. 119, pp. 5132-5143 (2020).":
        "Karimireddy, S.P., Kale, S., Mohri, M., Reddi, S.J., Stich, S., Suresh, A.T.: SCAFFOLD: Stochastic controlled averaging for federated learning. In: ICML 2020, PMLR, vol. 119, pp. 5132-5143 (2020). https://proceedings.mlr.press/v119/karimireddy20a.html.",
    "Li, X., Jiang, M., Zhang, X., Kamp, M., Dou, Q.: FedBN: Federated learning on non-IID features via local batch normalization. In: International Conference on Learning Representations (2021).":
        "Li, X., Jiang, M., Zhang, X., Kamp, M., Dou, Q.: FedBN: Federated learning on non-IID features via local batch normalization. In: International Conference on Learning Representations (2021). https://openreview.net/forum?id=6YEQUn0QICG.",
    "Reddi, S.J., Charles, Z., Zaheer, M., Garrett, Z., Rush, K., Konečný, J., Kumar, S., McMahan, H.B.: Adaptive federated optimization. In: International Conference on Learning Representations (2021).":
        "Reddi, S.J., Charles, Z., Zaheer, M., Garrett, Z., Rush, K., Konečný, J., Kumar, S., McMahan, H.B.: Adaptive federated optimization. In: International Conference on Learning Representations (2021). https://openreview.net/forum?id=LkFG3lB13U5.",
    "Liu, Y., Luo, G., Zhu, Y.: FedFMS: Exploring federated foundation models for medical image segmentation. In: Medical Image Computing and Computer Assisted Intervention -- MICCAI 2024, LNCS, vol. 15008, pp. 283-293. Springer Nature Switzerland (2024).":
        "Liu, Y., Luo, G., Zhu, Y.: FedFMS: Exploring federated foundation models for medical image segmentation. In: Medical Image Computing and Computer Assisted Intervention -- MICCAI 2024, LNCS, vol. 15008, pp. 283-293. Springer Nature Switzerland (2024). doi:10.1007/978-3-031-72111-3_27.",
    "Yu, Q., Liu, Y., Wang, Y., Xu, K., Liu, J.: Multimodal federated learning via contrastive representation ensemble. In: International Conference on Learning Representations (2023).":
        "Yu, Q., Liu, Y., Wang, Y., Xu, K., Liu, J.: Multimodal federated learning via contrastive representation ensemble. In: International Conference on Learning Representations (2023). https://openreview.net/forum?id=Hnk1WRMAYqg.",
    "Xiong, B., Yang, X., Qi, F., Xu, C.: A comprehensive survey on multimodal federated learning: taxonomy, challenges and future directions. ACM Comput. Surv. 56(9), 1-39 (2024).":
        "Huang, W., Wang, D., Ouyang, X., Wan, J., Liu, J., Li, T.: Multimodal federated learning: Concept, methods, applications and future directions. Inf. Fusion 112, 102576 (2024). doi:10.1016/j.inffus.2024.102576.",
    "Shi, Y., Xue, M., Zeng, Y., Zhang, J., Wan, J., Zhou, Y.: FedAMM: Federated Learning for Brain Tumor Segmentation with Arbitrary Missing Modalities. In: Medical Image Computing and Computer Assisted Intervention -- MICCAI 2025, LNCS, vol. 15967, pp. 203-213. Springer Nature Switzerland (2025).":
        "Shi, Y., Xue, M., Zeng, Y., Zhang, J., Wan, J., Zhou, Y.: FedAMM: Federated Learning for Brain Tumor Segmentation with Arbitrary Missing Modalities. In: Medical Image Computing and Computer Assisted Intervention -- MICCAI 2025, LNCS, vol. 15967, pp. 203-213. Springer Nature Switzerland (2025). doi:10.1007/978-3-032-04984-1_20.",
    "Poudel, P., Shrestha, P., Amgain, S., Shrestha, Y.R., Gyawali, P., Bhattarai, B.: CAR-MFL: Cross-modal augmentation by retrieval for multimodal federated learning with missing modalities. In: Medical Image Computing and Computer Assisted Intervention -- MICCAI 2024, LNCS, vol. 15010, pp. 102-112. Springer Nature Switzerland (2024).":
        "Poudel, P., Shrestha, P., Amgain, S., Shrestha, Y.R., Gyawali, P., Bhattarai, B.: CAR-MFL: Cross-modal augmentation by retrieval for multimodal federated learning with missing modalities. In: Medical Image Computing and Computer Assisted Intervention -- MICCAI 2024, LNCS, vol. 15010, pp. 102-112. Springer Nature Switzerland (2024). doi:10.1007/978-3-031-72117-5_10.",
    "Menze, B.H., Jakab, A., Bauer, S., Kalpathy-Cramer, J., Farahani, K., Kirby, J., Burren, Y., Porz, N., Slotboom, J., Wiest, R., et al.: The multimodal brain tumor image segmentation benchmark (BRATS). IEEE Trans. Med. Imaging 34(10), 1993-2024 (2015).":
        "Menze, B.H., Jakab, A., Bauer, S., Kalpathy-Cramer, J., Farahani, K., Kirby, J., Burren, Y., Porz, N., Slotboom, J., Wiest, R., et al.: The multimodal brain tumor image segmentation benchmark (BRATS). IEEE Trans. Med. Imaging 34(10), 1993-2024 (2015). doi:10.1109/TMI.2014.2377694.",
    "Bakas, S., Akbari, H., Sotiras, A., Bilello, M., Rozycki, M., Kirby, J.S., Freymann, J.B., Farahani, K., Davatzikos, C.: Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation labels and radiomic features. Sci. Data 4, 170117 (2017).":
        "Bakas, S., Akbari, H., Sotiras, A., Bilello, M., Rozycki, M., Kirby, J.S., Freymann, J.B., Farahani, K., Davatzikos, C.: Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation labels and radiomic features. Sci. Data 4, 170117 (2017). doi:10.1038/sdata.2017.117.",
    "Shi, X., Jain, R.K., Li, Y., Hou, R., Cheng, J., Bai, J., Zhao, G., Lin, L., Xu, R., Chen, Y.: TextBraTS: Text-guided volumetric brain tumor segmentation with innovative dataset development and fusion module exploration. In: Medical Image Computing and Computer Assisted Intervention -- MICCAI 2025, LNCS, vol. 15965, pp. 638-648. Springer Nature Switzerland (2025). doi:10.1007/978-3-032-04978-0_61.":
        "Shi, X., Jain, R.K., Li, Y., Hou, R., Cheng, J., Bai, J., Zhao, G., Lin, L., Xu, R., Chen, Y.: TextBraTS: Text-guided volumetric brain tumor segmentation with innovative dataset development and fusion module exploration. In: Medical Image Computing and Computer Assisted Intervention -- MICCAI 2025, LNCS, vol. 15965, pp. 638-648. Springer Nature Switzerland (2025). doi:10.1007/978-3-032-04978-0_61.",
}

NEW_REFERENCE = (
    "Xiang, Y., Wu, N., Yu, L., Yang, X., Cheng, K.-T., Yan, Z.: FedIA: Federated Medical Image "
    "Segmentation with Heterogeneous Annotation Completeness. In: Medical Image Computing and "
    "Computer Assisted Intervention -- MICCAI 2024, LNCS, vol. 15010, pp. 373-382. Springer Nature "
    "Switzerland (2024). doi:10.1007/978-3-031-72117-5_35."
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def body_paragraphs(root: etree._Element) -> list[etree._Element]:
    return root.xpath(".//w:body/w:p", namespaces=NS)


def paragraph_text(paragraph: etree._Element) -> str:
    return "".join(paragraph.xpath(".//w:t/text()", namespaces=NS))


def all_body_text(root: etree._Element) -> str:
    return "\n".join(paragraph_text(paragraph) for paragraph in body_paragraphs(root))


def set_text_node(node: etree._Element, value: str) -> None:
    node.text = value
    if value[:1].isspace() or value[-1:].isspace():
        node.set(f"{{{XML_NS}}}space", "preserve")
    else:
        node.attrib.pop(f"{{{XML_NS}}}space", None)


def replace_span_in_text_nodes(paragraph: etree._Element, old: str, new: str) -> None:
    nodes = paragraph.xpath(".//w:t", namespaces=NS)
    pieces = [node.text or "" for node in nodes]
    combined = "".join(pieces)
    if combined.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old!r}, found {combined.count(old)}")
    start = combined.index(old)
    end = start + len(old)
    positions: list[tuple[int, int]] = []
    cursor = 0
    for piece in pieces:
        positions.append((cursor, cursor + len(piece)))
        cursor += len(piece)
    first = next(i for i, (_, stop) in enumerate(positions) if start < stop)
    last = next(i for i, (begin, stop) in enumerate(positions) if begin < end <= stop)
    first_begin, _ = positions[first]
    _, last_stop = positions[last]
    prefix = pieces[first][: start - first_begin]
    suffix = pieces[last][len(pieces[last]) - (last_stop - end):]
    set_text_node(nodes[first], prefix + new + (suffix if first == last else ""))
    for index in range(first + 1, last):
        set_text_node(nodes[index], "")
    if first != last:
        set_text_node(nodes[last], suffix)


def replace_exact_paragraph(paragraph: etree._Element, replacement: str) -> None:
    if paragraph.xpath(".//m:oMath | .//m:oMathPara", namespaces=NS):
        raise ValueError("Reference replacement unexpectedly targeted a math paragraph")
    text_nodes = paragraph.xpath(".//w:t", namespaces=NS)
    if not text_nodes:
        raise ValueError("Reference paragraph has no text nodes")
    set_text_node(text_nodes[0], replacement)
    for node in text_nodes[1:]:
        set_text_node(node, "")


def apply_body_replacements(root: etree._Element) -> None:
    for old, new in BODY_REPLACEMENTS.items():
        matches = [paragraph for paragraph in body_paragraphs(root) if old in paragraph_text(paragraph)]
        if len(matches) != 1:
            raise ValueError(f"Expected one body match for {old!r}, found {len(matches)}")
        replace_span_in_text_nodes(matches[0], old, new)


def apply_reference_replacements(root: etree._Element) -> etree._Element:
    paragraphs = body_paragraphs(root)
    heading_index = next(
        index for index, paragraph in enumerate(paragraphs)
        if paragraph_text(paragraph) == "参考文献"
    )
    reference_paragraphs = paragraphs[heading_index + 1:]
    for old, new in REFERENCE_REPLACEMENTS.items():
        matches = [paragraph for paragraph in reference_paragraphs if paragraph_text(paragraph) == old]
        if len(matches) != 1:
            raise ValueError(f"Expected one reference match for {old[:60]!r}, found {len(matches)}")
        replace_exact_paragraph(matches[0], new)
    return reference_paragraphs[-1]


def append_reference(last_reference: etree._Element) -> None:
    new_paragraph = copy.deepcopy(last_reference)
    replace_exact_paragraph(new_paragraph, NEW_REFERENCE)
    last_reference.addnext(new_paragraph)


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


def reference_entries(root: etree._Element) -> list[str]:
    paragraphs = body_paragraphs(root)
    heading_index = next(
        index for index, paragraph in enumerate(paragraphs)
        if paragraph_text(paragraph) == "参考文献"
    )
    return [paragraph_text(paragraph) for paragraph in paragraphs[heading_index + 1:] if paragraph_text(paragraph)]


def cited_reference_numbers(text: str) -> set[int]:
    numbers: set[int] = set()
    for group in re.findall(r"\[([0-9,，\s–-]+)\]", text):
        for item in re.split(r"[,，]", group):
            item = item.strip()
            if not item:
                continue
            range_match = re.fullmatch(r"(\d+)\s*[–-]\s*(\d+)", item)
            if range_match:
                start, end = map(int, range_match.groups())
                numbers.update(range(start, end + 1))
            elif item.isdigit():
                numbers.add(int(item))
    return numbers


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
        raise ValueError("Result-table content changed")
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
    required_claim_citations = [
        "原始编码器及其几何编码逻辑[9,10]",
        "CREAM 表征损失[18]",
        "样本数加权分母中[12]",
        "FedProx[13] 不改变",
        "异构划分[22–24]",
        "标注完整性异质性[25]",
        "增强肿瘤（ET）区域[22,23]",
        "ICASSP 双栏通栏主图预留位置",
    ]
    missing = [item for item in required_claim_citations if item not in main_text]
    if missing:
        raise ValueError(f"Required claim-level citations are missing: {missing}")

    recent_years = sum(bool(re.search(r"\((2024|2025|2026)\)", item)) for item in references)
    if recent_years < 15:
        raise ValueError(f"Only {recent_years} references are from 2024-2026")

    return {
        "source": str(source),
        "source_sha256": EXPECTED_SOURCE_SHA256,
        "output": str(output),
        "output_sha256": sha256(output),
        "changed_package_parts": ["word/document.xml"],
        "preserved_macro_project": "word/vbaProject.bin" in zipfile.ZipFile(source).namelist(),
        "preserved_math_objects": len(canonical_math(output_root)),
        "preserved_result_tables": len(table_values(output_root)),
        "reference_count": len(references),
        "recent_reference_count_2024_2026": recent_years,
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
    last_reference = apply_reference_replacements(output_root)
    append_reference(last_reference)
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
        raise SystemExit("Usage: add_verified_references_and_citations.py SOURCE.docm OUTPUT.docm")
    result = build(Path(sys.argv[1]), Path(sys.argv[2]))
    print(json.dumps(result, ensure_ascii=False, indent=2))
