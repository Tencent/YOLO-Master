# YOLO-Master-Loop 完整技术架构、实验总账与协作复现手册（飞书完整版）

> **文档版本**：v2.0（全量无压缩协作交接版）  
> **更新日期**：2026-12-10  
> **代码仓库与分支**：`Tencent/YOLO-Master` — `origin/feat/yolo-master-loop-20261204`（核心代码 + 全套实验脚本 + 环境锁已全部同步至 GitHub）  
> **共享存储根目录**：`/vepfs_comp_robot/comp_robot/home/xu.lin/`（50 TB 持久化集群存储 VePFS，`/comp_robot/home/xu.lin` 指向同一挂载点）  
> **协作目标**：在严格对齐 **`Objects365v1 + GoldG (VG/GQA + Flickr30k)`** 的公平数据协议下，完成 **全 6 档（`Nano / Small / Medium / Large / XLarge / Ultra`）实时单帧循环开放世界目标检测家族** 训练与评测，全面冲击同档位 SOTA（对标 `YOLO-Worldv2`、`YOLO-UniOW`、`YOLOE-v8 / 11 / 26` 及 `Grounding DINO`）。

---

## 一、项目定位、核心科学假设与范式演进

### 1.1 为什么现有开放检测器需要一次范式跃迁？
当前开放世界 / 开放词汇目标检测长期割裂为两条互不兼容的路线：
1. **实时 OV-YOLO 路线（`YOLO-Worldv2` / `YOLO-UniOW` / `YOLOE`）**：单次静态前向（`K=1`），无论画面多拥挤、遮挡多严重都消耗固定算力；只能做 **Mode B（给词检测）**，无法在无提示词时发现真正未知的物体，也缺乏校准的认知不确定性；视觉提示往往需要额外训练专用编码器（如 YOLOE 的 SAVPE）。
2. **重型 DETR / 开集路线（`PROB` / `OW-DETR` / `Grounding DINO` / `DINO-X`）**：靠多层独立 Transformer 堆叠获得强语义对齐，但参数臃肿、推理非实时，难以落地端侧。

**YOLO-Master-Loop** 的核心定位是：**把 LLM 中的 System-1 / System-2（快慢思考）与 Test-Time Scaling 引入毫秒级实时 YOLO 检测器**——通过**单帧权值共享循环（Weight-Shared Single-Frame Recurrent Loop）**，在 **0 额外参数** 下支持推理期 $K=1 \to 2 \to 3$ 动态步数扩展，并在同一个 **512 维单位超球面 $\mathbb{S}^{511}$** 上首次统一：
- **Mode A（开集未知类检测 + 零参数动力学不确定性）**
- **Mode B（开放词汇 Text Prompt + 零训练 0.0M 额外参数 Visual/Hybrid Prompt）**
- **RDD（跨档位免适配器循环动力学蒸馏）**

### 1.2 核心科学假设（Manifold Refinement Dynamics Hypothesis）
在权值共享循环 $t=1 \to K$ 的迭代过程中，定义网格 $i$ 的跨步自由能收缩量 $\Delta E_i = E_i^{(1)} - E_i^{(K)}$ 与超球面特征漂移量 $D_i = 1 - \langle V_i^{(K)}, V_i^{(1)} \rangle$。我们提出并**在 5,000 张真实图像上严格验证了三态正交能量签名**：
- **清晰已知目标**：第 1 步已接近对应类别原型，$\Delta E_{\text{clear}} \approx 0$（轻微正向收敛）；
- **遮挡 / 模糊 / 困难已知目标**：循环迭代借助上下文与残差反馈持续降低语义熵，$\Delta E_{\text{hard}} > 0$（显著正向收缩）；
- **真正未知目标（OOD / Unknown）**：由于不在已知类语义流形上，受反同化动力学约束拒绝向错误已知类坍缩，$\Delta E_{\text{unk}} \le 0$。

### 1.3 架构四代演进脉络
| 代际 | 核心改动 | 解决的关键问题 |
|---|---|---|
| **V1（基础循环）** | `SharedLoopBlock` + `Step-Private BN` + `F0 Anchor Injection` + `Open-Coda` 检测头 | 证明权值共享循环在 Mode A/B 下同参反超静态基线 `B1/B2/B3`，解决 BN 统计量跨步漂移与高频退化 |
| **V2（闭环预测编码 + RepRTA）** | 引入标量反馈 $[\operatorname{sg}(O^{(t-1)}), \operatorname{sg}(E^{(t-1)})]$ + 推理零开销 `RepRTA` 残差文本适配器 | 让第 $t$ 步显式感知第 $t-1$ 步的不确定性与前景度，同时在不增推理延迟前提下微调冻结 CLIP 文本空间 |
| **V3-SemFB（语义假设-残差反馈 + FastViT 全系）** | 升级为向量级 Top-4 语义假设残差 $\operatorname{sg}(V^{(t-1)} - \hat{W}^{(t-1)})$（零初始化 `512→32→C` 低秩瓶颈）+ 全 6 档 `MobileCLIP2-FastViT` 主干 | 释放全系视觉-语言预训练对齐红利，兼容无损加载 V2 权重，打通 `4.3M N` 到 `119.6M U` 完整缩放律 |
| **Phase 2–4（1:1 均衡 + 6 项 SOTA 杠杆 + RDD）** | `47% GoldG` 均衡集 + 同义词安全难负样本 + `STAL` + `ProgLoss` + `Multi-Scale` + `CS-SD` + 差分学习率 + **`RDD` 循环动力学蒸馏** | 根治长尾 `AP_r` 遗忘，将旗舰 `Ultra (119.6M)` 的超球面几何与二阶循环思考轨迹无损灌入 `N / S / M / L` |

---

## 二、核心算法与数学设计详解

### 2.1 512 维单位超球面 $\mathbb{S}^{511}$ 统一表征
- 所有 6 档模型（无论 Neck 通道是 `C=128` 还是 `C=384`）在 `Open-Coda` 语义分支末端均投影至 512 维并做 L2 归一化，得到视觉单位向量 $V_i^{(t)} \in \mathbb{S}^{511}$。
- 冻结 `MobileCLIP2-B` 文本编码器将任意词表（O365 365 类、GoldG 45,216 短语、COCO 80 类、LVIS 1,203 类）编码为单位文本原型 $w_c \in \mathbb{S}^{511}$。
- 类别 Logit 为：
  $$z_{i,c}^{(t)} = \tau \cdot \langle V_i^{(t)}, \tilde{w}_c \rangle + b_{\text{cls}}$$
  其中可学习温度 $\tau \in [1, 30]$（Mode A 为 $[1, 12]$），先验偏置初始化 $b_{\text{cls}} = -4.6$，避免早期梯度爆炸与 $\tau$ 饱和；$\tilde{w}_c$ 为经过 `RepRTA` 轻量残差变换后的文本原型（推理期离线折叠，**0 运行时文本编码开销**）。

### 2.2 权值共享循环块（`SharedLoopBlock`）与 `V3-SemFB`
- **多尺度非对称设计**：P3 (`80×80`) 采用 `3×3 DWConv + 1×1 PWConv` 保留高频定位边缘，P4 (`40×40`) 采用残差卷积交互，P5 (`20×20`) 采用全局自注意力（`MHSA`）聚合场景级语义。
- **两大防退化机制**：
  1. **`Step-Private BN`**：每一步 $t \in \{1, 2, 3\}$ 独占独立的 BatchNorm 统计量（推理期静态展开后可与卷积 100% 融合，ONNX 导出数值误差 `max_diff = 1.53e-5`）；
  2. **`F0 Anchor Injection`**：每步循环均注入初始主干锚点特征 $F_0$，防止多步迭代冲淡浅层定位细节。
- **`V3-SemFB` 语义假设-残差反馈**：在第 $t-1$ 步结束后，取 Top-4 候选类别的概率加权合成假设原型 $\hat{W}_i^{(t-1)} = \sum_{c \in \text{Top-}4} \tilde{p}_{i,c}^{(t-1)} \tilde{w}_c$，计算语义残差 $r_i^{(t-1)} = \operatorname{sg}(V_i^{(t-1)} - \hat{W}_i^{(t-1)})$，经零初始化低秩瓶颈 `512 → 32 → C`（`<0.05 GFLOPs`）注入第 $t$ 步循环状态，实现真正的“提出假设 → 计算语义误差 → 下一轮纠偏”闭环。

### 2.3 Mode A 零参数动力学不确定性（关键科学发现与去偏修正）
- **历史踩坑（Objectness 混杂偏差）**：初始方案用 $U_{\text{unk}}(i) = O_i^{(K)} \cdot \sigma(\beta(E_i^{(K)} - m_{\text{out}})) \cdot \exp(-\gamma \max(0, \Delta E_i))$。在 `Ours-F 300e` 上实测发现：Known 的平均前景得分 $O^{(K)} = 0.598$ 远高于 Unknown 的 $0.252$（相差 `2.37×`），直接乘 $O^{(K)}$ 反而把 Known 分数拉高，导致 OOD AUROC 跌至 `0.5130`。
- **去偏修正得分 `S_unk`**：剔除 $O^{(K)}$ 混杂项，纯用自由能与步间能量阻尼：
  $$S_{\text{unk}}(i) = \sigma\!\big(\beta(E_i^{(K)} - m_{\text{out}})\big) \cdot \exp\!\big(-\gamma \max(0, \Delta E_i)\big)$$
  在 5,000 图实测中 AUROC 达到 **`0.6452`**，稳定超越静态自由能 $E^{(K)}$（`0.6365`, `+0.87%`）与静态置信度 $1 - \max p$（`0.6416`, `+0.36%`）。

### 2.4 零训练、0.0M 额外参数 Visual & Hybrid Prompt（`eval_loop_visual_prompt.py`）
直接复用同一套 512 维超球面权重，**无需任何额外训练与参数**：
1. **无泄露 Support 提取**：从 `lvis_v1_train.json` 为每类抽取 `3-shot` 参考框，利用模型第 2 步输出的类别无关前景概率平方 $(O_j^{(2)})^2$ 与框中心高斯核 $\mathcal{G}(j, B_{\text{ref}})$ 做前景加权池化，并减去参考图背景均值 $\bar{V}_{\text{bg}}$ 做白化去偏（解决框内背景混入与 CLIP 跨模态锥形偏移）：
   $$w_c^{\text{vis}} = \text{Normalize}\!\left( \frac{\sum_{j \in B_{\text{ref}}} (O_j^{(2)})^2 \mathcal{G}(j, B_{\text{ref}}) V_j^{(2)}}{\sum_{j \in B_{\text{ref}}} (O_j^{(2)})^2 \mathcal{G}(j, B_{\text{ref}})} - \lambda_{\text{bg}} \bar{V}_{\text{bg}} \right)$$
2. **双标量校准与混合融合**：默认参数 `--shots-per-cat 3 --lambda-bg 0.3 --tau-vis 10.0 --bias-vis -6.5 --alpha-hybrid 0.75`，在 `S / L / U` 三档稳定带来 **`+2.0% ~ +2.9% AP`** 与 **`+5% ~ +7% AP_r`** 的零成本增益。

### 2.5 训练期 6 项 SOTA 杠杆（全部集成于 `train_loop_probe.py` & `loss_open_loop.py`）
1. **动态批词表 + 分层核心 + 同义词安全语义难负样本**：`--dynamic-vocab 160 --dynamic-vocab-core 365 --hard-neg-ratio 0.35`。离线预计算 `[45216, 24]` 语义近邻表，自动屏蔽余弦相似度 `cos > 0.93` 的真同义词（防止把 `"couch"` 当成 `"sofa"` 的负样本误杀）。
2. **`loop_geo` 软负样本 Objectness 监督**：用 DFL 边缘锐度 × 跨步框一致性对未匹配锚点做软降权，避免像标准 BCE 那样把漏标/未知物体压死。
3. **`STAL` 小目标增强 + `ProgLoss` + `--multi-scale`**：`--stal-small-boost 1.0 --use-progloss --multi-scale`（多尺度训练覆盖 `480–768`），针对性弥补 `FastViT` 小目标召回。
4. **`CS-SD` 跨步自蒸馏**：`--lambda-distill 0.2`，将 $K=2/3$ 软概率分布蒸馏回 $K=1$，大幅抬升快模式早退精度同时保留难例跨步漂移轨迹。
5. **随机 $K=3$ 采样**：`--p-step3 0.15`，确保测试时外推到 $K=3$ 步无分布偏移。
6. **三段式差分学习率**：`--backbone-lr-scale 0.2 --reprta-lr-scale 0.1`（主干 `0.2×` 保护预训练对齐，RepRTA `0.1×` 根治长程训练语义漂移，Neck/Loop/Head `1.0×`）。

### 2.6 `RDD` 循环动力学蒸馏（Recurrent Dynamics Distillation）
通过 `--teacher-cfg / --teacher-weights / --teacher-distill-weight 0.5` 开启：
- **免适配器跨档直连**：冻结教师（`Ultra 119.6M`, `BF16 no_grad`）与学生（`N/S/M/L`）共享同一 512 维超球面 $\mathbb{S}^{511}$，无需任何中间特征投影层，部署时 **`+0.0M` 参数、`+0.0ms` 延迟**。
- **前景门控掩码（$O_T > 0.25$）**：仅在教师确认存在前景物体的网格上施加蒸馏，等价于在 O365/GoldG 漏标物体上自动提供柔和的长尾软监督，同时杜绝背景误报自激。
- **终点 + 二阶轨迹双迁移**：同时对齐超球面余弦嵌入、温度软化 Logit KL、软 Objectness，以及**二阶循环动力学（Z-score 标准化后的能量收缩 $\Delta E$ + 步间特征漂移 $D$）**，让 `4.3M Nano` 也能学会大模型的慢思考纠偏轨迹。

---

## 三、代码仓库与文件级索引地图

### 3.1 核心源码（全部位于 `origin/feat/yolo-master-loop-20261204`）
| 路径 | 职责说明 |
|---|---|
| `ultralytics/nn/modules/loop.py` | `MobileCLIP2Backbone`（支持全部 5 档 Apple 权重与 3 种 checkpoint 前缀 `image_encoder.model.` / `module.visual.trunk.` / `visual.trunk.`）、`SharedLoopBlock`、`StepPrivateBN`、`V3-SemFB` 残差反馈模块 |
| `ultralytics/nn/modules/head_open.py` | `OpenCodaDetect` 开放词汇/开集统一检测头（512 维超球面投影、`RepRTA` 适配器、`cls_bias`、动态批词表切片 `set_active_classes`） |
| `ultralytics/nn/tasks.py` | `LoopDetectionModel`（前向展开 $t=1 \dots K$、反馈注入、输出 `boxes / scores / obj / energy / delta_E / drift`） |
| `ultralytics/utils/loss_open_loop.py` | `OpenLoopLoss`（Box/DFL + 超球面 VFL/BCE + `loop_geo` Obj + `L_mono` + `L_contract` + `L_open` + `STAL` + `ProgLoss` + `CS-SD`） |
| `ultralytics/engine/exporter_loop.py` | 双静态图（`K=1` / `K=2`）ONNX 导出器与 Step-Private BN 离线融合校验 |
| `scripts/train_loop_probe.py` | Mode A / Mode B 统一 DDP 训练主入口（含 EMA、动态词表、难负样本表、多尺度、差分 LR、`RDD` 教师蒸馏） |
| `scripts/eval_loop_zeroshot.py` | Mode B Zero-Shot COCO / LVIS (`minival Fixed AP`) 评测入口（支持 `--score-mode obj_cls / obj_sqrt_cls / cls`、`--max-nms 10000`） |
| `scripts/eval_loop_visual_prompt.py` | 零训练 3-shot Visual Prompt & Hybrid Prompt LVIS 评测入口 |
| `scripts/eval_loop_open.py` | Mode A OWOD 评测入口（`Known mAP / Val-Hard / U-Recall / A-OSE / WI / S_unk AUROC / ΔE` 签名统计） |
| `scripts/encode_clip_prototypes.py` | 离线编码 CLIP/MobileCLIP2-B 文本原型库（支持 `--use-synonyms` LVIS 同义词集成） |
| `tests/test_loop_forward_export.py` | 核心前向、梯度、动态词表、静态导出等价性单元测试（`19/19 PASSED`） |

### 3.2 模型 YAML 配置（`ultralytics/cfg/models/loop/`）
- **主力 6 档家族（Phase 2–4 现役）**：
  - `yolo_master_loop_fastvit_n_v3_semfb.yaml`（`N`, `4.3M` 部署 / `4.87M` 训练, `fastvit_t8`, `C=128`）
  - `yolo_master_loop_fastvit_v3_semfb.yaml`（`S`, `14.7M` / `15.29M`, `mobileclip2_s0`, `C=256`）
  - `yolo_master_loop_fastvit_m_s1_v3_semfb.yaml`（`M`, `24.8M` / `25.42M`, `mobileclip_s1`, `C=256`）
  - `yolo_master_loop_fastvit_m_v3_semfb.yaml`（`L-256`, `39.54M`, `mobileclip2_s2`, `C=256`，Phase 1 已训 25e）
  - `yolo_master_loop_fastvit_l320_v3_semfb.yaml`（`L-320`, `41.0M` / `41.60M`, `mobileclip2_s2`, `C=320`，Phase 3 宽颈版）
  - `yolo_master_loop_fastvit_x_v3_semfb.yaml`（`X`, `68.4M` / `69.03M`, `mobileclip2_s3`, `C=320`）
  - `yolo_master_loop_fastvit_u_v3_semfb.yaml`（`U`, `119.0M` / `119.61M`, `mobileclip2_s4`, `C=384`）
- **历史对照与消融 YAML**：`yolo_master_loop_s.yaml`（Mode A `Ours-F`）、`yolo_master_loop_b1_k1.yaml`、`yolo_master_loop_b2_unshared.yaml`、`yolo_master_loop_b3_deeper.yaml`、`yolo_master_loop_ov_s.yaml`、`yolo_master_loop_ov_m.yaml`、`yolo_master_loop_ov_m_v2.yaml`、`yolo_master_loop_fastvit_v2.yaml` 等。

### 3.3 协作分支同步状态透明说明
- **已推送至 `origin/feat/yolo-master-loop-20261204`**：与 A100 集群正在训练和产出全部 checkpoint 的代码 **100% 字节级一致**，且已包含 `scripts/loop_experiments/` 全部 7 个一键脚本与 `docs/loop_repro/` 环境锁和本文档。
- **暂未合入的本地扩展（保留在维护者本地工作区）**：包含 6 个 Dec 9 的扩展重构文件（`visual_prompt_loop.py`、`exporter_loop.py` 扩展等），为确保与正在运行的 checkpoint `state_dict` 100% 兼容暂未推送，待 Phase 2 完赛验证兼容性后再单独合入。

---

## 四、数据集、预训练权重与 VePFS 路径全景

### 4.1 严格对齐 YOLOE / YOLOE-26 的训练数据集
不使用 V3Det / OpenImages，严格对齐 **`Objects365v1 + GoldG (VG/GQA + Flickr30k)`**：
- **数据来源（均已下载清洗落盘于 VePFS）**：
  - `Objects365v1`：`600,469` 张训练图，`365` 个核心类别；
  - `GoldG — VG/GQA`（`final_mixed_train_no_coco.json`）：`46,380` 张图（0 缺失）；
  - `GoldG — Flickr30k`（`final_flickr_separateGT_train.json` + `flickr30k-images.zip`）：`29,781` 张图（0 缺失）；
  - 联合总词表：**`45,216` 个开放短语**（`[0, 365)` 为 O365 核心类，`[365, 45216)` 为 GoldG 开放短语）。
- **两版配比 YAML（极其重要！）**：
  - ❌ **旧版 `o365_goldg_joint.yaml`**（仅 2× GoldG：`600K O365 + 152K GoldG = 752,832` 图，**仅 `20%` GoldG**）：Phase 1 实测证明 25e 后会导致 LVIS `AP_r` 遗忘掉点 `-4.02%`，**现已废弃**。
  - ✅ **现役 `o365_goldg_balanced.yaml`**（7× GoldG：`600,469 O365 + 7×76,151 GoldG = 1,133,526` 图/epoch，**`47.0%` GoldG ≈ 1:1 均衡配比**，严格对齐 YOLOE 官方采样比）：Phase 2–4 全部强制使用此配置。

### 4.2 共享 VePFS 关键路径速查表
| 资产类型 | VePFS 绝对路径 | 规模 / 校验状态 |
|---|---|---|
| **代码与实验目录** | `/vepfs_comp_robot/comp_robot/home/xu.lin/codes/YOLO-Master-Loop` | 含 `runs/` 与 `repro_snapshot/` |
| **Python 虚拟环境** | `/vepfs_comp_robot/comp_robot/home/xu.lin/codes/.artifacts/yolo_master_coco_venv/bin/python` | `torch 2.5.1+cu124`, `CUDA 12.4`, `cuDNN 90100` |
| **1:1 均衡数据集 YAML** | `/comp_robot/home/xu.lin/datasets/o365_goldg_joint/o365_goldg_balanced.yaml` | `1,133,526` 图/epoch（0 corrupt） |
| **离线文本原型库** | `/comp_robot/home/xu.lin/datasets/clip_prototypes/` | `o365_goldg_joint_mclip2b.pt` (`45216×512`)、`coco_mclip2b.pt`、`lvis_mclip2b_syn.pt` (`128 MB`) |
| **COCO / LVIS 评测数据** | `/comp_robot/home/xu.lin/public_data/{coco2017,lvis}/` & `/comp_robot/home/xu.lin/datasets/coco2017_unified` | COCO val2017 (`5,000` 图) / LVIS minival (`4,809` 图, `804` 活跃类) |
| **MobileCLIP2-S0 (S 档)** | `/comp_robot/home/xu.lin/ckpts/MobileCLIP2-S0/mobileclip2_s0.pt` | `287 MB` · 无损加载 **`766 / 766`** |
| **MobileCLIP-S1 (M 档)** | `/comp_robot/home/xu.lin/ckpts/MobileCLIP-S1/mobileclip_s1.pt` | `326 MB` · 无损加载 **`1,418 / 1,418`** |
| **MobileCLIP2-S2 (L 档)** | `/comp_robot/home/xu.lin/ckpts/MobileCLIP2-S2/mobileclip2_s2.pt` | `380 MB` · 无损加载 **`1,554 / 1,554`** |
| **MobileCLIP2-S3 (X 档)** | `/comp_robot/home/xu.lin/ckpts/MobileCLIP2-S3/mobileclip2_s3.pt` | `951 MB` · 无损加载 **`1,454 / 1,454`** |
| **MobileCLIP2-S4 (U 档)** | `/comp_robot/home/xu.lin/ckpts/MobileCLIP2-S4/mobileclip2_s4.pt` | `1.7 GB` · 无损加载 **`1,454 / 1,454`** |

---

## 五、全 6 档模型家族与严格同档位 SOTA 对标表

> **铁律**：所有横向对比必须严格按参数档位对齐（绝不拿 `39.5M L` 档去和 `10.7M S` 档混比），评测口径统一为 **Zero-Shot LVIS `minival Fixed AP` (640×640, Text / Visual)**。

| 档位 | 我方模型（部署参数） | 主干 / 宽度 | `YOLO-Worldv2` | `YOLO-UniOW` | `YOLOE-v8 / 11` (Text/Vis) | `YOLOE-26` (Text/Vis) | 我方当前阶段状态 |
|---|---|---|---|---|---|---|---|
| **`N`** | `Loop-N` (`4.3M`) | `fastvit_t8` / `128` | — | — | — | `YOLOE-26n (3.9M)`: `24.7 / 21.9` | **Phase 4B**（等 `U` 完赛后用 `RDD` 训） |
| **`S`** | `Loop-S` (`14.7M`) | `MobileCLIP2-S0` / `256` | `S (~13M)`: `24.4–26.2` | `S (7.5M)`: `26.2` | `v8s (12.3M)`: `27.9/26.2`<br>`11s (10.7M)`: `27.5/26.3` | `YOLOE-26s (10.7M)`: `30.8 / 28.6` | 旧 20% GoldG 已达 Text `22.56%` / Hybrid **`24.57%`**；**Phase 4A** 用 `1:1 + RDD` 冲刺 |
| **`M`** | `Loop-M` (`24.8M`) | `MobileCLIP-S1` / `256` | `M (25.9M)`: `31.0–32.4` | `M (16.2M)`: `31.8` | `v8m (26.4M)`: `32.6/31.0`<br>`11m (21.0M)`: `33.0/31.4` | `YOLOE-26m (21.3M)`: `35.4 / 33.9` | **Phase 3A**（等 `U` 完赛后用 `1:1 + RDD` 训） |
| **`L`** | `Loop-L320` (`41.0M`) | `MobileCLIP2-S2` / `320` | `L (43.7M)`: `35.0–35.5` | `L (29.4M)`: `34.6` | `v8l (43.5M)`: `35.9/34.2`<br>`11l (26.0M)`: `35.2/33.7` | `YOLOE-26l (25.5M)`: `37.8 / 36.3` | 旧 `L-256` 已达 COCO **`43.55%`**、LVIS `26.87%` / Hybrid **`28.71%`**；**Phase 3B** 切 `L320 + 1:1 + RDD` |
| **`X`** | `Loop-X` (`68.4M`) | `MobileCLIP2-S3` / `320` | — | — | — | `YOLOE-26x (55.2M)`: `40.6 / 38.5` | **Phase 2B 在跑**（`1:1` 均衡 15e，明晚 ~20:30 完赛） |
| **`U`** | `Loop-U` (`119.0M`) | `MobileCLIP2-S4` / `384` | — | — | 对标 `Grounding DINO-T (172M, 27.4%)` / `DINO-L (341M, 33.9%)` | 旗舰教师档 | **Phase 2A 在跑**（仅 5e 旧配比已达 **`29.77%` Text / `32.36%` Hybrid**，明晚 ~22:00 完赛） |

---

## 六、完整历史实验总账（保留全部演进数据）

### 6.1 Mode A：开集未知类检测（`VOC-COCO OWOD Task-1`, `val2017_open` 全量 5,000 图）

| 模型配置 | Params / GFLOPs | 轮数 | Known mAP50 | **Known mAP50-95** | **Val-Hard** | U-Recall | **A-OSE ↓** | **WI ↓** | `S_unk` AUROC | $\Delta E_{\text{unk}}$ |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B1` (`K=1`, No Loop) | 4.89M / 18.62G | 100e | 52.87% | 35.21% | 5.08% | 35.48% | 272 | 0.0267 | — | — |
| `B2` (Unshared `K=2`) | 5.88M / 22.28G | 90e | 54.46% | 37.45% | 5.67% | 27.32% | 338 | 0.0267 | — | — |
| `B3` (Deeper `K=1`) | 7.87M / 22.27G | 100e | 54.13% | 36.28% | 5.23% | 32.61% | 233 | 0.0237 | — | — |
| **`Ours-F (loop_geo)` `K=1`** | 4.90M / 18.62G | 300e | 56.96% | 35.95% | 5.44% | 24.52% | **133** | **0.0144** | — | — |
| **`Ours-F (loop_geo)` `K=2`** | **4.90M / 22.28G** | **300e** | 55.80% | **`38.13%`** | **`5.95%`** | 24.66% | **177** | **0.0159** | **`0.6452`** (`+0.87%` vs $E_K$) | **`-0.0049` ✅** |
| **`Ours-F (loop_geo)` `K=3`** | 4.90M / 25.94G | 300e | 55.33% | 37.85% | 5.91% | **26.74%** | 214 | 0.0192 | — | — |
| 消融：`PROB (ema_soft)` `K=2` | 4.90M / 22.28G | 300e | — | 39.87% | — | 24.57% | 194 | 0.0159 | `0.6391` (`-1.27%` vs $E_K$) | `+0.0319` ❌ |
| 消融：`Standard BCE` `K=2` | 4.90M / 22.28G | 300e | — | 43.42% | — | 28.38% | 148 | 0.0132 | `0.7777` (`-0.42%` vs $E_K$) | 压垮 `Obj(U)=0.135` |

> **Mode A 结论（100% 闭环）**：`Ours-F (loop_geo)` 是唯一严格满足三态正交能量签名（$\Delta E_{\text{hard}}=+0.0326 > \Delta E_{\text{clear}}=+0.0154 > 0 > \Delta E_{\text{unk}}=-0.0049$）且步间阻尼 `S_unk` 带来稳定正向 OOD AUROC 增益的方案；同时同权重 `K=1→2` 带来 `+2.18% mAP50-95` 与 `+9.4%` 相对 Val-Hard 增益，且 `K=3` 进一步拉升 `U-Recall` 至 `26.74%`。

### 6.2 Mode B：开放词汇检测完整演进表（从 4.96M 到 119.6M）

| 演进阶段 & 模型 | 参数量 | 数据配比 & 轮数 | ZS-COCO (`K=2`) | LVIS Text (`K=1`) | LVIS Text (`K=2 Syn`) | LVIS Text (`K=3`) | LVIS Hybrid (`K=2`, 0 额外参数) |
|---|---:|---|---:|---:|---:|---:|---:|
| **路线 A `B1-OV` (静态)** | 4.95M | O365v1 30e (CLIP-B/32) | 25.88% (`K=1`) | 11.04% (全量) | — | — | — |
| **路线 A `Ours-OV-s`** | 4.96M | O365v1 30e (CLIP-B/32) | **26.41%** (`+6.82%` vs K1) | 8.55% (全量) | 11.08% (全量) | — | — |
| **路线 B `OV-M` E25/50** | 10.47M | O365+2×GQA 1,644 类 | 33.40% (`+4.23%`) | 11.58% (全量) | 14.44% (全量, `AP_r 12.09%`) | — | — |
| **V2-Feedback E20 (从零训)** | 10.48M | O365+2×GQA 1,644 类 | 35.08% | — | 19.72% (`minival`, K3 `AP_r 15.39%`) | — | — |
| **`S` FastViT-V2 E30** | 14.7M | O365+2×GQA 1,644 类 | **40.34%** (`142.8 FPS`) | — | 23.24% (`AP_r 15.29%`) | — | — |
| **`S` GoldG-RepRTA E10** | 14.7M | 20% GoldG 45K (均匀负样本) | 39.60% (E25) | — | **23.93%** (`K=3`, `AP_r 20.22%`) | — | — |
| **`S` V3-SemFB+CS-SD E20** | 14.7M | 20% GoldG 45K (`0.1×RepRTA`) | 39.22% (`124.7 FPS`) | **21.25%** (`+1.20%`) | 22.56% (`obj_cls`) | — | **`24.57%`** (`+2.01%`, 超 `YOLO-Worldv2-S`) |
| **`L` V3-SemFB E05** | 39.5M | 20% GoldG 45K (无 `0.1×RepRTA`) | 40.03% | — | 25.92% (`AP_r 23.48%`) | — | **`28.71%`** (`AP_r 26.68 / AP_c 29.01`) |
| **`L` V3-SemFB E10** | 39.5M | 20% GoldG 45K | 43.04% | — | **26.87%** (`AP_r 24.56%`) | — | — |
| **`L` V3-SemFB E25** | 39.5M | 20% GoldG 45K | **`43.55%`** (`AP_l 59.26%`) | 24.62% | 25.31% (`AP_r 20.54%`, 遗忘 `-4.02%`) | 25.10% | **`28.21%`** (`+2.90%`, Visual-Only `19.48%`) |
| **`Ultra` V3-SemFB E05** | **119.6M** | 20% GoldG 45K + 6 项 SOTA 杠杆 | **`43.69%`** (`AP_l 62.26%`) | **28.34%** | **`29.77%`** (`--score-mode cls`, **`AP_r 25.54%`**) | 28.75% (`AP_r 25.17%`) | **`32.36%`** (**`AP_r 31.60%`** `/ AP_c 32.66 / AP_f 32.23`) |

### 6.3 关键消融：推理打分模式（`Ultra E05`, 零训练 0 额外参数）
| `--score-mode` | LVIS `AP` | `AP50` | `AP75` | **`AP_r`** | `AP_c` | `AP_f` | 结论 |
|---|---:|---:|---:|---:|---:|---:|---|
| `obj_cls` ($\alpha=1.0$) | 29.46% | 40.06% | 31.88% | 24.48% | 29.84% | 30.01% | `obj` 对长尾稀缺类偏保守 |
| `obj_sqrt_cls` ($\alpha=0.5$) | 29.66% | 40.49% | 32.12% | 24.83% | 30.21% | 30.05% | 单调上升 |
| **`cls` ($\alpha=0.0$)** | **`29.77%`** (`+0.31%`) | **`40.84%`** (`+0.78%`) | **`32.18%`** | **`25.54%`** (**`+1.06%`**) | **`30.25%`** | **`30.10%`** | **Mode B LVIS 评测统一采用 `--score-mode cls`** |

---

## 七、当前在跑任务与周六关停自动保护状态

两台 8×A100 节点预计本周六（2026-12-12）关停，**共享存储 VePFS 不变**，且两个旗舰任务均会在周五晚间自然完赛并自动跑完评测：

| 节点 | 在跑任务 | 配置要点 | 预计首个均衡检查点 | 预计完赛时间 | 自动评测守护脚本 |
|---|---|---|---|---|---|
| **`event-engine-1`** | **Phase 2A `Ultra (119.6M)`** (`v3_fastvit_u_s4_goldg_balanced_12e`) | 从 `E05` 热启动，`1:1` 均衡集 12e，`batch=96`, `lr0=2.5e-4`, 每 4e 存档 | `epoch_004.pt`<br>今晚 ~23:30 | **明晚 ~22:00** | `repro_snapshot/watch_eval_ultra_final.sh` (`PID 174626`) → 自动落盘 `eval_final/` |
| **`event-engine-2`** | **Phase 2B `XLarge (69.0M)`** (`v3_fastvit_x_s3_goldg_balanced_15e`) | 从头训，`1:1` 均衡集 15e，`batch=128`, `lr0=3.5e-4`, 每 5e 存档 | `epoch_005.pt`<br>今晚 ~22:25 | **明晚 ~20:30** | `repro_snapshot/watch_eval_xlarge_final.sh` (`PID 109809`) → 自动落盘 `eval_final/` |

VePFS 现场备份目录 `/vepfs_comp_robot/comp_robot/home/xu.lin/codes/YOLO-Master-Loop/repro_snapshot/` 已额外归档：`code_snapshot_20261210.tar.gz` (`20 MB`)、`requirements_a100_lock.txt`、`eval_logs_20261210.tar.gz`、`MIGRATION_AND_REPRO_GUIDE.md` 与全部一键启动脚本。

---

## 八、合作者零门槛上手与全套一键运行命令

### 8.1 拉取代码（若使用新服务器且挂载同一 VePFS，30 秒即可开跑）
```bash
# 方式 1：直接在共享 VePFS 目录拉取或新建协作工作目录
git clone -b feat/yolo-master-loop-20261204 git@github.com:Tencent/YOLO-Master.git YOLO-Master-Loop-Collab
cd YOLO-Master-Loop-Collab

# 若新集群未复用 VePFS 虚拟环境，按锁文件重建环境：
# pip install -r docs/loop_repro/requirements_a100_lock.txt
```

### 8.2 Phase 3 & Phase 4 一键启动命令（均在 `scripts/loop_experiments/`）
所有脚本均支持环境变量覆盖（`REPO` / `PY` / `DATA_YAML` / `PROTO_PT` / `NPROC` / `PORT` / `SAVE_DIR`）。等明晚 `Ultra` 完赛产出 `epoch_012.pt` 后，合作者直接开跑剩余 4 档：

```bash
TEACHER="/vepfs_comp_robot/comp_robot/home/xu.lin/codes/YOLO-Master-Loop/runs/loop_ov/v3_fastvit_u_s4_goldg_balanced_12e/epoch_012.pt"

# Phase 3A：Medium (24.8M, MobileCLIP-S1, C=256) + Ultra RDD（8×A100, batch=192, 15e）
bash scripts/loop_experiments/run_phase3_m_rdd.sh "$TEACHER"

# Phase 3B：Large-320 (41.0M, MobileCLIP2-S2, C=320) + Ultra RDD（8×A100, batch=160, 15e）
bash scripts/loop_experiments/run_phase3_l320_rdd.sh "$TEACHER"

# Phase 4A：Small (14.7M, MobileCLIP2-S0, C=256) + Ultra RDD（8×A100, batch=256, 15e）
bash scripts/loop_experiments/run_phase4_s_rdd.sh "$TEACHER"

# Phase 4B：Nano (4.3M, fastvit_t8, C=128) + Ultra RDD（8×A100, batch=256, 20e）
bash scripts/loop_experiments/run_phase4_n_rdd.sh "$TEACHER"
```

### 8.3 全档位通用 5 路并行评测（3–5 分钟出全套指标）
```bash
# <tier> 可选: n | s | m | l | l320 | x | u
bash scripts/loop_experiments/eval_all_benchmarks.sh \
  m \
  runs/loop_ov/v3_fastvit_m_s1_goldg_balanced_rdd_15e/epoch_015.pt \
  runs/loop_ov/v3_fastvit_m_s1_goldg_balanced_rdd_15e/eval_e15
```
该脚本自动在 GPU 0–4 并行完成：
- `GPU 0`：ZS-COCO val2017 (`K=2`)
- `GPU 1/2/3`：LVIS `minival Fixed AP` (`K=1 / 2 / 3`, 同义词原型, `--score-mode cls`)
- `GPU 4`：零训练 3-shot Visual-Only & Hybrid Prompt (`K=2`)

---

## 九、后续深度优化底牌与 Gate 3 部署路线图

等 `Ultra balanced E04 / E12` 和 `XLarge balanced E05 / E15` 出分后，按实测曲线决定是否启用以下进阶优化：
1. **针对 `FastViT` 小目标 `AP_s` 偏弱**（`Ultra E05` COCO `AP_l=62.26%` vs `AP_s=23.32%`）：若多尺度 + STAL 后 `AP_s` 仍有空间，可在训练末期增加 2–3e 的 `768/800` 高分辨率精调，或在 Neck 加入轻量 `P2→P3` 高频旁路。
2. **针对 45K GoldG 短语噪声**：若 `Ultra balanced E04` 的 `AP_r` 增幅低于预期，可将 GoldG 原始长短语清洗为干净的 **noun-phrase（名词核心词）** 并采用 batch-local 区域-文本对比损失。
3. **Visual-Only Prompt 单独冲分**：当前 `eval_loop_visual_prompt.py` 中 `--bias-vis -6.5` 偏宽松（导致 Visual-Only 框数多达 270 万），收紧至 `-7.5 ~ -8.0` 可同步拉高纯 Visual Prompt 栏分数。
4. **Gate 3 TensorRT FP16 物理延迟压测**：在装有 `trtexec` 的环境（A100 / 4090 / Orin）使用 `exporter_loop.py` 导出 `K=1 / K=2` 双静态 TRT Engine，测出 Batch=1 真实 `ms/img` 帕累托曲线；若需进一步压缩 P3 `K=2` 延迟，启用已设计好的 **静态定长 25-Tile 批处理 `Tile-SparseLoop`**（将 $80\times80$ 划为 100 个 $8\times8$ Tile，仅对 Top-25 高风险 Tile 打包 `[B*25, C, 10, 10]` 跑第 2 步循环+解码头，砍掉 75% P3 计算量且 100% 保持静态 TRT 图）。

---

## 十、实战避坑清单（协作必读，少踩 90% 的坑）

1. **绝不双机同时首次构建 `labels.cache`**：VePFS 上 `goldg/labels.cache` 现已建好；若换新路径需首次扫描 `1,133,526` 张图，**务必只开 1 台机等扫描 100% 落盘后再开第 2 台**，否则并发写损坏缓存报 `EOFError: Ran out of input`。
2. **绝不在 `Ultra (119.6M)` 训练同卡跑评测**：`Ultra` 训练常驻 `61–63 GiB / 80 GiB`（多尺度峰值 `~72 GiB`），叠加 `eval_loop_zeroshot.py`（`~11 GiB`）必 OOM。
3. **LVIS 评测禁止改高 `--conf-thresh`**：必须保持 `--conf-thresh 0.001`（改 `0.005` 会直接掉 `1.05% Fixed AP`），`--max-nms 10000`（默认已对齐，30000 在共享卡上会拖慢 10 倍）。
4. **Mode B LVIS 必须用 `--score-mode cls`**：比默认 `obj_cls` 零训练多拿 `+1.06% AP_r`；但 Mode A 开集评测必须保留 `obj` 分支。
5. **所有训练脚本必须 `export PYTHONPATH="$REPO"`**：否则子进程可能导入系统旧版 `ultralytics`。
6. **不要覆盖正在运行的 `loop.py / head_open.py / tasks.py`**：除非确认 `state_dict` 键名 100% 向后兼容。
7. **评测 checkpoint 加载务必过滤 `criterion.*` 键**：EMA checkpoint 可能包含 `criterion.ema_mu/ema_var`，自定义评测脚本需忽略 `criterion.` 前缀（现有 `eval_loop_*.py` 已处理）。
8. **严禁跨参数档位对比**：所有表格与汇报严格按 `N / S / M / L / X / U` 同档位对比，同时列出 `YOLO-Worldv2`、`YOLO-UniOW`、`YOLOE-v8/11/26`。
9. **不要在 `train_loop_probe.py` 去掉 `--reprta-lr-scale 0.1`**：否则超过 10e 后 `RepRTA` 适配器会漂移导致 LVIS `AP_r` 退化。
10. **Git 推送规范**：所有协作代码推送至 `feat/yolo-master-loop-20261204`（若 22 端口受限，使用 `git -c core.sshCommand="ssh -p 443 -o HostName=ssh.github.com" push origin feat/yolo-master-loop-20261204`），切勿直接推送 `main`。
