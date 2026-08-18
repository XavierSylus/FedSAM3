"""Revise the Chinese FedSAM3-Hetero manuscript while preserving DOCM internals."""

from __future__ import annotations

import copy
import hashlib
import json
import sys
import zipfile
from pathlib import Path

from lxml import etree


W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
XML_NS = "http://www.w3.org/XML/1998/namespace"
NS = {"w": W_NS, "m": M_NS}
W = f"{{{W_NS}}}"
M = f"{{{M_NS}}}"

EXPECTED_SOURCE_SHA256 = "77a8db51fe9b8f41e4995c7f6d807eae5164b2439126fbff022aff29c4d902dd"

PLAIN_REPLACEMENTS = {
    "FedSAM3-Hetero：面向模态缺失异构联邦脑肿瘤分割的参数级路由与多协议评估":
        "FedSAM3-Hetero：面向客户端模态异质联邦脑肿瘤分割的逐参数聚合路由与多协议评估",
    "摘要—医学图像联邦学习中的客户端可仅具备文本、仅具备图像，或同时具备图像与文本；相应的监督信号和可优化参数并不相同。FedSAM3-Hetero 将该差异编码为三类客户端与五类参数组，并通过 U/R 逐参数路由明确活跃客户端的零更新计入与合格上传的聚合边界。本文整合历史 A–D 协议、代码对齐的 U/R × FedAvg/FedProx 主实验，以及 2/3 客户端参与/模态组成鲁棒性检查。历史协议显示，多模态参与是主要收益来源；当前 2×2 实验中，R 相对 U 在 FedAvg 和 FedProx 下均呈现更高 Dice/IoU 与更低 HD95；而在 2/3 条件下，U-FedAvg 仅呈现小于种子波动的轻微平均趋势。这些结果表明，参数级路由提供可审计的异构协作边界，其效果取决于活跃客户端组成与优化条件，而不应被概括为单一路由规则的普适优越性。":
        "摘要—医学图像联邦学习中的机构可能仅持有文本表征、仅持有图像与标注，或持有配对图文；不同客户端因而具有不同的本地目标与可优化参数。FedSAM3-Hetero 将这一差异显式建模为三类客户端、客户端特定的优化/上传作用域和五类参数组，并以 U（unrestricted）与 R（restricted）两种逐参数聚合规则比较“所有活跃客户端含零更新计入”与“仅对合格实际上传者重归一化”。模型保持 SAM3 编码器及其几何编码逻辑，并在冻结编码器主干的条件下训练适配器、融合与分割相关模块。历史 A–D 协议表明，多模态参与是该协议的主要收益来源；代码对齐的 2×2 实验中，R 在 FedAvg 和 FedProx 下均呈现更高的平均 Dice/IoU 与更低的平均 HD95；同时改变参与比例和活跃模态组成的 2/3 检查中，U/R 平均差异小于跨种子波动。上述结果支持逐参数聚合边界的可审计性，但其性能效应仅适用于当前客户端组成、训练配置与图像单模态验证协议。",
    "关键词：联邦学习；医学图像分割；模态缺失；异构客户端；参数级路由；SAM3":
        "关键词：联邦学习；医学图像分割；客户端模态异质性；逐参数聚合；受限路由；SAM3",
    "脑肿瘤分割服务于病灶定位、体积评估和治疗规划。联邦学习使多机构能够在不集中迁移原始医学数据的条件下协同训练[11, 12]。然而，临床机构在图像模态、文本语义和监督方式上并不一致；把所有客户端更新直接混合，可能使不同责任边界的参数相互干扰。":
        "脑肿瘤分割服务于病灶定位、体积评估和治疗规划。卷积网络、Transformer 及近期重建或频域增强方法持续改进该任务的分割能力[1–5]；SAM2、医学领域适配、文本引导以及 SAM3 相关方法进一步引入基础模型与语义提示[6–10]。然而，这些方法通常假设训练输入和监督形式在数据源之间保持一致，难以直接刻画跨机构的客户端模态异质性。",
    "本文关注的不是增加模态数量本身，而是客户端更新是否适合进入某一参数组的聚合。实现层面，FedSAM3-Hetero 固定三类客户端、逐参数模态白名单和样本数加权规则；U/R 对照只改变路由方式及其对应的零更新规则，FedAvg/FedProx 对照只增加近端项。这样的协议将机制解释限定在可核验的更新边界内。":
        "本文关注的不是增加模态数量本身，而是客户端更新是否适合进入某一参数的聚合。客户端优化器决定本地可更新参数及上传键；服务器端 R 模式白名单仅在上传之后筛选合格聚合者，U 模式则将未上传参数按零更新计入全部活跃客户端的样本数加权分母。U/R 对照只改变这一聚合契约，FedAvg/FedProx 对照只改变是否加入近端项，从而把机制解释限定在可核验的更新边界内。",
    "本文贡献如下：1）将文本、图像和多模态客户端的本地目标及上传作用域写成明确契约；2）以五类可训练参数组实现服务器端逐参数 U/R 路由；3）在历史协议、代码对齐 2×2 和 2/3 客户端参与/模态组成三类实验中，区分多模态参与收益、路由与优化器比较，以及客户端组成敏感性，从而给出具有条件边界的证据链。":
        "本文贡献如下：1）以与代码一致的三类本地目标、优化范围和上传作用域明确客户端责任边界；2）以五类可训练参数组实现服务器端逐参数 U/R 聚合，并记录上传者、合格者、零更新与归一化权重；3）通过历史协议、代码对齐的 2×2 主实验和 2/3 客户端参与/模态组成检查，分别评估多模态参与、路由—优化器组合及客户端组成敏感性，同时明确图像单模态验证和当前数据划分限定的证据边界。",
    "文本专属客户端不计算分割损失：其私有文本特征经投影后，与已停止梯度的轮次全局文本原型计算文本损失。图像专属客户端仅以 Dice+BCE 分割损失更新。多模态客户端在私有图像、掩码和文本特征上计算分割损失，并在公共代理批次上计算 CREAM 表征损失和显式文本对齐损失：":
        "文本专属客户端不计算分割损失：其私有文本特征经投影后，与停止梯度的轮次全局文本原型计算原型逻辑损失。图像专属客户端采用软 Dice 与正类加权二元交叉熵（WBCE）的组合损失；WBCE 的正类权重按每个批次、每个通道的负/正体素比计算，无正体素时取 1，并以停止梯度的 Dice/WBCE 梯度范数比缩放，使最终分割损失为等权的 Dice 与尺度校准 WBCE 之和。多模态客户端在私有图像、掩码和文本特征上计算同一分割损失，并在公共代理批次上计算 CREAM 表征损失和显式文本对齐损失：",
    "系统对全部可训练、可上传的命名参数分类，而不聚合缓冲区。参数组为文本适配器、视觉适配器、文本参数、图像参数和融合参数：":
        "系统对全部可训练的命名参数分类；客户端仅上传其优化器键集合，服务器不聚合命名缓冲区。参数组为文本适配器、视觉适配器、文本参数、图像参数和融合参数：",
    "在 U（unrestricted）路由中，全部活跃客户端均保留在样本数加权分母中：":
        "U（unrestricted）仅表示服务器聚合时不施加模态白名单过滤，并不表示客户端上传未优化参数。聚合时，全部活跃客户端均保留在样本数加权分母中：",
    "当前 FedProx 单元固定 μ=0.01，FedAvg 单元 μ=0。服务器还以 EMA 更新全局图像和文本表征，当前 α=0.9，公共代理固定来自多模态客户端且每轮使用 4 个批次。该表征路径不决定参数路由；它作为训练中的辅助状态单独记录。":
        "当前 FedProx 单元固定 μ=0.01，FedAvg 单元固定 μ=0。服务器每轮从多模态客户端的公共数据加载器中读取最多 4 个批次，提取并平均得到当轮原始图像代理与文本代理；标准主路径将这组原始代理直接返回客户端，用于 CREAM 与文本对齐。服务器另以 α=0.9 对图像和文本全局表征做 EMA 更新并将其作为检查点与审计状态保存；该 EMA 状态不是标准主路径中返回客户端的损失代理，也不决定参数路由。",
    "主实验固定当前代码定义的客户端角色、参数组、数据、训练控制与三种随机种子，仅比较 U/R 路由和 FedAvg/FedProx 基线。表 2 汇总四个正式单元，并以 R 相对同一基线 U 的配对差异报告路由效应。":
        "主实验固定当前代码定义的客户端角色、参数组、数据顺序、训练控制与三种随机种子，仅比较 U/R 聚合契约和 FedAvg/FedProx 基线。表 2 汇总四个正式单元，并以 R 相对同一基线 U 的同种子配对差异报告路由关联；每轮参数审计同时核对上传范围、模态资格、零更新及样本权重。",
    "在 FedAvg 下，R 相对 U 的 Dice 和 IoU 分别提高 0.097102 和 0.097804，HD95 降低 11.867 mm；在 FedProx 下，相应变化为 +0.111809、+0.112652 和 −12.479 mm。两个基线下均呈相同方向，且 R 在 WT、TC 和 ET 的区域 Dice 中均高于对应 U 单元。FedProx 对 R 的附加改善小于 U/R 路由差异，而对 U 的平均变化接近于零，说明本协议的主要区分因素是逐参数路由边界。":
        "在 FedAvg 下，R 相对 U 的 Dice 和 IoU 分别提高 0.097102 和 0.097804，HD95 降低 11.867 mm；在 FedProx 下，相应变化为 +0.111809、+0.112652 和 −12.479 mm。两个基线下的平均差异方向一致，且 R 在 WT、TC 和 ET 的区域 Dice 中均高于对应 U 单元。FedProx 对 R 的附加平均改善小于同一基线内的 U/R 差异，而对 U 的平均变化接近于零；在 n=3 且未进行假设检验的证据范围内，这表明逐参数聚合边界是本协议中更主要的区分条件，而非普适因果结论。",
    "补充实验只启用 image-only 与 multimodal 客户端，以相同 FedAvg 框架、60 轮训练和三个随机种子比较 U-FedAvg 与 R-FedAvg。该设置同时改变了总参与比例和活跃客户端中的模态组成，故用于鲁棒性检查，而非纯缺模态比例的因果检验。表 3 报告各 seed 及其平均值。":
        "补充实验只启用图像专属客户端与多模态客户端，以相同 FedAvg 框架、60 轮训练和三个随机种子比较 U-FedAvg 与 R-FedAvg。该设置同时改变总参与比例和活跃客户端的模态组成，故仅作为组成敏感性检查，不能解释为参与比例或单一缺失模态因素的独立因果检验。表 3 报告各随机种子及其平均值。",
    "表 3. 在 2/3 客户端参与率、60 轮训练和三个随机种子下的 U-FedAvg 与 R-FedAvg 最终分割结果。":
        "表 3. 在 2/3 客户端参与率、60 轮训练和三个随机种子下的 U-FedAvg 与 R-FedAvg 最终分割结果。↑/↓ 表示数值越大/越小越好，HD95 的单位为 mm。",
    "FedSAM3-Hetero 将模态异构性落实为可审计的客户端目标、五类参数组和服务器端 U/R 聚合契约。三类实验给出互补证据：历史协议表明多模态参与是主要收益来源；代码对齐的完整 2×2 比较显示 R 在两种优化器基线下均具有一致的平均改善；2/3 客户端参与/模态组成检查显示，在同时改变参与比例与活跃模态组成的该协议下，U/R 的平均差异小于跨种子波动，并呈现区域间权衡。因而，本文的贡献不是把某一条路由规则表述为普适最优，而是提供能明确记录、检验并解释这种条件依赖性的参数级协作框架。":
        "FedSAM3-Hetero 将客户端模态异质性落实为可审计的本地目标、优化/上传作用域、五类参数组和服务器端 U/R 聚合契约。历史协议、代码对齐的 2×2 主实验与 2/3 客户端组成检查形成互补证据：多模态参与是历史协议的主要收益来源；R 在当前完整三客户端主实验的两种优化器基线下均呈现一致方向的平均改善；当参与比例与活跃模态组成同时改变时，U/R 平均差异则小于跨种子波动并伴随区域权衡。因此，本文支持的是逐参数协作边界的可记录、可复核与条件依赖性，而不是任一路由规则在所有联邦场景中的普适最优性。",
}

INSERTIONS = [
    {
        "anchor": "脑肿瘤分割服务于病灶定位、体积评估和治疗规划。联邦学习使多机构能够在不集中迁移原始医学数据的条件下协同训练[11, 12]。然而，临床机构在图像模态、文本语义和监督方式上并不一致；把所有客户端更新直接混合，可能使不同责任边界的参数相互干扰。",
        "template": "脑肿瘤分割服务于病灶定位、体积评估和治疗规划。联邦学习使多机构能够在不集中迁移原始医学数据的条件下协同训练[11, 12]。然而，临床机构在图像模态、文本语义和监督方式上并不一致；把所有客户端更新直接混合，可能使不同责任边界的参数相互干扰。",
        "text": "联邦平均与异构优化研究分别关注通信效率、局部漂移、控制变量、特征偏移和服务器自适应[11–16]；面向医学分割的联邦基础模型[17]、多模态对比表征与综述[18, 19]以及任意缺失模态方法[20, 21]进一步扩展了可协作的数据形态。BraTS 及其衍生资源为脑肿瘤分割与图文建模提供了实验基础[22–24]。但这些研究尚未直接回答一个实现层问题：当客户端未优化某参数时，它是否仍应进入该参数的聚合分母，以及模态白名单应作用于上传还是上传后的聚合资格。",
    },
    {
        "anchor": "客户端与本地目标",
        "template": "在第 t 轮，服务器向所有启用客户端下发同一轮全局参数；客户端优化器不跨轮保留。客户端集合由文本专属、图像专属和多模态三部分构成，三者互不重叠：",
        "text": "模型以 SAM3 集成为基础，不替换原始编码器及其几何编码逻辑。主实验采用默认冻结编码器主干的设置，仅训练适配器、融合头、文本提示与输出相关模块，以及医学分割头/解码器；图像输入尺寸为 256×256，输出为三个 BraTS 区域通道。",
    },
    {
        "anchor": "评估协议与证据边界",
        "template": "所有实验以最终 Dice、IoU 和 HD95 评价分割性能；数值以表中报告的三个随机种子均值和样本标准差呈现，U/R 差异按同一随机种子配对。三类实验的客户端构成与训练协议并不完全相同：历史 A–D 用于记录早期探索性协议，当前 2×2 用于代码对齐的主比较，2/3 实验用于联合改变参与比例与活跃模态组成后的鲁棒性检查。因此，本文在各协议内部进行定量比较，不以不同协议间的绝对 Dice 高低作因果推断。",
        "text": "代码对齐的 2×2 主实验采用 BraTS 2020 异构划分[22, 23]：文本专属、图像专属和多模态客户端的清单各含 86 个私有病例。输入尺寸为 256×256；真实批量大小为 1，经 4 步梯度累积得到有效批量大小 4；每轮本地训练 1 个 epoch，共训练 60 轮。随机种子为 3407、3408 和 3409；余弦学习率调度含 5 轮预热，验证每轮执行。四个正式单元除 U/R 路由和 FedAvg/FedProx（μ=0 或 0.01）外保持配置一致。",
    },
    {
        "anchor": "所有实验以最终 Dice、IoU 和 HD95 评价分割性能；数值以表中报告的三个随机种子均值和样本标准差呈现，U/R 差异按同一随机种子配对。三类实验的客户端构成与训练协议并不完全相同：历史 A–D 用于记录早期探索性协议，当前 2×2 用于代码对齐的主比较，2/3 实验用于联合改变参与比例与活跃模态组成后的鲁棒性检查。因此，本文在各协议内部进行定量比较，不以不同协议间的绝对 Dice 高低作因果推断。",
        "template": "所有实验以最终 Dice、IoU 和 HD95 评价分割性能；数值以表中报告的三个随机种子均值和样本标准差呈现，U/R 差异按同一随机种子配对。三类实验的客户端构成与训练协议并不完全相同：历史 A–D 用于记录早期探索性协议，当前 2×2 用于代码对齐的主比较，2/3 实验用于联合改变参与比例与活跃模态组成后的鲁棒性检查。因此，本文在各协议内部进行定量比较，不以不同协议间的绝对 Dice 高低作因果推断。",
        "text": "全局模型验证仅调用图像输入，不注入文本或全局提示。三个输出通道在 0.5 阈值下转换为满足嵌套关系的全肿瘤（WT）、肿瘤核心（TC）和增强肿瘤（ET）区域。Dice 与 IoU 先在二维样本上计算，再依次对样本和三个区域作宏平均；预测与真值均为空时记为 1，仅一方为空时记为 0。HD95 则按 NIfTI 元数据重建具有物理体素间距的三维病例，并对病例和区域作宏平均；双方均为空时记为 0 mm，仅一方为空时记为该物理体积的空间对角线长度。因此，表中指标不是体素级微平均结果。",
    },
    {
        "anchor": "FedSAM3-Hetero 将模态异构性落实为可审计的客户端目标、五类参数组和服务器端 U/R 聚合契约。三类实验给出互补证据：历史协议表明多模态参与是主要收益来源；代码对齐的完整 2×2 比较显示 R 在两种优化器基线下均具有一致的平均改善；2/3 客户端参与/模态组成检查显示，在同时改变参与比例与活跃模态组成的该协议下，U/R 的平均差异小于跨种子波动，并呈现区域间权衡。因而，本文的贡献不是把某一条路由规则表述为普适最优，而是提供能明确记录、检验并解释这种条件依赖性的参数级协作框架。",
        "template": "FedSAM3-Hetero 将模态异构性落实为可审计的客户端目标、五类参数组和服务器端 U/R 聚合契约。三类实验给出互补证据：历史协议表明多模态参与是主要收益来源；代码对齐的完整 2×2 比较显示 R 在两种优化器基线下均具有一致的平均改善；2/3 客户端参与/模态组成检查显示，在同时改变参与比例与活跃模态组成的该协议下，U/R 的平均差异小于跨种子波动，并呈现区域间权衡。因而，本文的贡献不是把某一条路由规则表述为普适最优，而是提供能明确记录、检验并解释这种条件依赖性的参数级协作框架。",
        "text": "当前证据仍限于 BraTS 2020 的固定异构划分、三个客户端、三个随机种子和 60 轮训练，尚未覆盖外部多中心数据、更多客户端规模或不同参与拓扑；2/3 检查还同时改变了参与比例与模态组成。加之验证采用图像单模态推理，本文不能据此声称外部临床泛化能力，也不能分离估计参与比例的独立因果效应。后续工作应在保持逐参数审计契约不变的前提下，开展外部验证并分别控制客户端数量、模态组成与参与率。",
    },
]

MIXED_REPLACEMENTS = {
    "式（2）中，Lcream=Linter+Lintra，Lalign 由投影后的公共文本表征与全局文本表征计算；当前对比学习温度 τ=0.07，λcream 在当前 2×2 配置中固定为 0.1，且不存在独立的λalign。多模态分支默认在分割与特征提取时使用文本辅助，图像专属分支不注入文本提示。": [
        "式（2）中，",
        "；",
        " 由投影后的公共文本代理与轮次全局文本代理计算。当前服务器代理为单向量，跨模态项与该对齐项均进入单代理分支：相似度先除以 0.07，所得 logit 再除以 0.5（等效分母为 0.035）。",
        " 在当前 2×2 配置中固定为 0.1，且不存在独立的 ",
        "。多模态分支在分割与特征提取时使用文本辅助；图像专属分支不注入文本提示。",
    ],
    "文本适配器 PTA与文本参数 PT 允许文本专属和多模态客户端上传；视觉适配器 PVA 与图像参数PI 允许图像专属和多模态客户端上传；融合参数 PF仅允许多模态客户端上传。该白名单由参数名分类和客户端模态共同决定，服务器只接纳符合该边界的更新。": [
        "客户端本地优化/上传范围与服务器 R 模式聚合资格是两层机制：文本专属客户端只优化并上传 fusion_head.text_proj；图像专属客户端优化并上传除该投影层外的全部可训练参数；多模态客户端优化并上传全部可训练参数。在 R 模式资格判断中，文本适配器 ",
        " 与文本参数 ",
        " 仅接受文本专属与多模态客户端；视觉适配器 ",
        " 与图像参数 ",
        " 仅接受图像专属与多模态客户端；融合参数 ",
        " 仅接受多模态客户端。该白名单只筛选实际上传后的聚合资格，不扩展任何客户端的本地优化或上传作用域。",
    ],
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paragraph_text(paragraph: etree._Element) -> str:
    return "".join(paragraph.xpath(".//w:t/text()", namespaces=NS))


def paragraph_all_text(paragraph: etree._Element) -> str:
    return "".join(
        node.text or ""
        for node in paragraph.xpath(".//w:t | .//m:t", namespaces=NS)
    )


def body_paragraphs(root: etree._Element) -> list[etree._Element]:
    return root.xpath(".//w:body/w:p", namespaces=NS)


def first_run_properties(paragraph: etree._Element) -> etree._Element | None:
    run_properties = paragraph.find(".//w:r/w:rPr", namespaces=NS)
    return copy.deepcopy(run_properties) if run_properties is not None else None


def set_text_node(text_node: etree._Element, value: str) -> None:
    text_node.text = value
    if value[:1].isspace() or value[-1:].isspace():
        text_node.set(f"{{{XML_NS}}}space", "preserve")
    else:
        text_node.attrib.pop(f"{{{XML_NS}}}space", None)


def replace_plain_paragraph(paragraph: etree._Element, replacement: str) -> None:
    if paragraph.xpath(".//m:oMath | .//m:oMathPara", namespaces=NS):
        raise ValueError("Plain replacement unexpectedly targeted a math paragraph")
    paragraph_properties = paragraph.find(W + "pPr")
    run_properties = first_run_properties(paragraph)
    for child in list(paragraph):
        if child is not paragraph_properties:
            paragraph.remove(child)
    run = etree.SubElement(paragraph, W + "r")
    if run_properties is not None:
        run.append(run_properties)
    text = etree.SubElement(run, W + "t")
    set_text_node(text, replacement)


def make_paragraph_like(template: etree._Element, text: str) -> etree._Element:
    paragraph = etree.Element(W + "p", nsmap=template.nsmap)
    paragraph_properties = template.find(W + "pPr")
    if paragraph_properties is not None:
        paragraph.append(copy.deepcopy(paragraph_properties))
    run = etree.SubElement(paragraph, W + "r")
    run_properties = first_run_properties(template)
    if run_properties is not None:
        run.append(run_properties)
    text_node = etree.SubElement(run, W + "t")
    set_text_node(text_node, text)
    return paragraph


def direct_text_runs(paragraph: etree._Element) -> list[etree._Element]:
    return [
        child for child in paragraph
        if child.tag == W + "r" and child.xpath(".//w:t", namespaces=NS)
    ]


def replace_direct_run_texts(paragraph: etree._Element, replacements: list[str]) -> None:
    runs = direct_text_runs(paragraph)
    if len(runs) != len(replacements):
        raise ValueError(
            f"Expected {len(replacements)} direct text runs, found {len(runs)} in {paragraph_all_text(paragraph)!r}"
        )
    for run, replacement in zip(runs, replacements):
        nodes = run.xpath(".//w:t", namespaces=NS)
        set_text_node(nodes[0], replacement)
        for node in nodes[1:]:
            set_text_node(node, "")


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


def cited_reference_numbers(text: str) -> set[int]:
    numbers: set[int] = set()
    for group in __import__("re").findall(r"\[([0-9,，\s–-]+)\]", text):
        for item in __import__("re").split(r"[,，]", group):
            item = item.strip()
            if not item:
                continue
            range_match = __import__("re").fullmatch(r"(\d+)\s*[–-]\s*(\d+)", item)
            if range_match:
                start, end = map(int, range_match.groups())
                numbers.update(range(start, end + 1))
            elif item.isdigit():
                numbers.add(int(item))
    return numbers


def reference_entries(root: etree._Element) -> list[str]:
    paragraphs = body_paragraphs(root)
    index = next(i for i, paragraph in enumerate(paragraphs) if paragraph_text(paragraph) == "参考文献")
    return [paragraph_text(paragraph) for paragraph in paragraphs[index + 1:] if paragraph_text(paragraph)]


def insert_paragraphs(root: etree._Element) -> None:
    for spec in INSERTIONS:
        paragraphs = body_paragraphs(root)
        anchors = [p for p in paragraphs if paragraph_text(p) == spec["anchor"]]
        templates = [p for p in paragraphs if paragraph_text(p) == spec["template"]]
        if len(anchors) != 1 or len(templates) != 1:
            raise ValueError(
                f"Insertion anchor/template mismatch: anchor={len(anchors)}, template={len(templates)}"
            )
        anchor = anchors[0]
        anchor.addnext(make_paragraph_like(templates[0], spec["text"]))


def apply_replacements(root: etree._Element) -> None:
    for before, after in PLAIN_REPLACEMENTS.items():
        matches = [p for p in body_paragraphs(root) if paragraph_text(p) == before]
        if len(matches) != 1:
            raise ValueError(f"Expected one plain paragraph match, found {len(matches)} for {before[:50]!r}")
        replace_plain_paragraph(matches[0], after)

    for before, run_texts in MIXED_REPLACEMENTS.items():
        matches = [p for p in body_paragraphs(root) if paragraph_all_text(p) == before]
        if len(matches) != 1:
            raise ValueError(f"Expected one mixed paragraph match, found {len(matches)} for {before[:50]!r}")
        replace_direct_run_texts(matches[0], run_texts)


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
    if reference_entries(output_root) != reference_entries(source_root):
        raise ValueError("Reference entries changed")
    if len(body_paragraphs(output_root)) != len(body_paragraphs(source_root)) + len(INSERTIONS):
        raise ValueError("Unexpected body paragraph count")

    equation_numbers = [
        paragraph_text(paragraph)
        for paragraph in body_paragraphs(output_root)
        if paragraph_text(paragraph) in {f"({i})" for i in range(1, 9)}
    ]
    if equation_numbers != [f"({i})" for i in range(1, 9)]:
        raise ValueError(f"Equation numbering changed: {equation_numbers}")

    main_text = "\n".join(paragraph_all_text(paragraph) for paragraph in body_paragraphs(output_root))
    required = [
        "正类加权二元交叉熵",
        "等效分母为 0.035",
        "fusion_head.text_proj",
        "白名单只筛选实际上传后的聚合资格",
        "最多 4 个批次",
        "EMA 状态不是标准主路径中返回客户端的损失代理",
        "全局模型验证仅调用图像输入",
        "物理体积的空间对角线长度",
        "当前证据仍限于 BraTS 2020",
    ]
    missing = [term for term in required if term not in main_text]
    if missing:
        raise ValueError(f"Required code-aligned content is missing: {missing}")
    if "仅以 Dice+BCE 分割损失更新" in main_text:
        raise ValueError("The under-specified segmentation-loss description remains")
    if "仅允许多模态客户端上传。该白名单" in main_text:
        raise ValueError("Upload scope and R-mode eligibility remain conflated")
    if "每轮使用 4 个批次" in main_text:
        raise ValueError("Proxy batch count is still stated as an exact count")

    children = output_root.xpath(".//w:body/*", namespaces=NS)
    for number in range(1, 4):
        caption_index = next(
            i for i, child in enumerate(children)
            if child.tag == W + "p" and paragraph_text(child).startswith(f"表 {number}.")
        )
        table_index = next(
            i for i, child in enumerate(children[caption_index + 1:], start=caption_index + 1)
            if child.tag == W + "tbl"
        )
        if table_index <= caption_index:
            raise ValueError(f"Table {number} is not cited before placement")

    uncited = sorted(set(range(1, 25)) - cited_reference_numbers(main_text))
    if uncited:
        raise ValueError(f"Reference citation coverage is incomplete: {uncited}")

    return {
        "source": str(source),
        "source_sha256": EXPECTED_SOURCE_SHA256,
        "output": str(output),
        "output_sha256": sha256(output),
        "changed_package_parts": ["word/document.xml"],
        "preserved_macro_project": True,
        "preserved_math_objects": len(canonical_math(output_root)),
        "preserved_numbered_equations": 8,
        "preserved_result_tables": len(table_values(output_root)),
        "preserved_references": len(reference_entries(output_root)),
        "revised_plain_paragraphs": len(PLAIN_REPLACEMENTS),
        "revised_mixed_math_paragraphs": len(MIXED_REPLACEMENTS),
        "inserted_paragraphs": len(INSERTIONS),
        "structural_validation": "passed",
    }


def build(source: Path, output: Path) -> dict[str, object]:
    if sha256(source) != EXPECTED_SOURCE_SHA256:
        raise ValueError("The selected source does not match the approved manuscript")
    existing_output_hash = sha256(output) if output.exists() else None
    if existing_output_hash not in {
        None,
        "da6bdbb735e98f00e760e27429db43db7b7cd0522cb48728039fc251b5052205",
        "b140af8850fbd6455d926458824d339e2f01b98b2e90f3585b329df17745d23b",
    }:
        raise FileExistsError(f"Refusing to overwrite an unrecognized existing output: {output}")

    with zipfile.ZipFile(source) as source_zip:
        payloads = {name: source_zip.read(name) for name in source_zip.namelist()}
    source_root = etree.fromstring(payloads["word/document.xml"])
    output_root = copy.deepcopy(source_root)

    insert_paragraphs(output_root)
    apply_replacements(output_root)
    payloads["word/document.xml"] = etree.tostring(
        output_root,
        xml_declaration=True,
        encoding="UTF-8",
        standalone=True,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    staging_output = output.with_name(f"{output.stem}.next{output.suffix}")
    if staging_output.exists():
        raise FileExistsError(f"Refusing to overwrite existing staging output: {staging_output}")
    with zipfile.ZipFile(staging_output, "w", compression=zipfile.ZIP_DEFLATED) as output_zip:
        for name, payload in payloads.items():
            output_zip.writestr(name, payload)

    report = validate(source, staging_output, source_root)
    staging_output.replace(output)
    report["output"] = str(output)
    report["output_sha256"] = sha256(output)
    return report


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: revise_submission_code_aligned_docm.py SOURCE.docm OUTPUT.docm")
    report = build(Path(sys.argv[1]), Path(sys.argv[2]))
    print(json.dumps(report, ensure_ascii=False, indent=2))
