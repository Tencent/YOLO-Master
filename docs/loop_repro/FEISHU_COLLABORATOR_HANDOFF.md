# YOLO-Master-Loop 协作实验与复现手册（飞书文档版）

> **更新日期**：2026-12-10  
> **GitHub 分支**：`feat/yolo-master-loop-20261204`（所有核心代码与全套实验脚本均已同步）  
> **核心目标**：基于严格对齐的 `Objects365v1 + GoldG (VG/GQA + Flickr30k)` 数据协议，完成 **全 6 档（`N / S / M / L / X / U`）实时循环开放词汇目标检测家族** 训练与评测，全面冲击同档位 SOTA（对标 `YOLO-Worldv2`、`YOLO-UniOW`、`YOLOE-v8/11/26` 及 `Grounding DINO`）。

---

## 一、项目核心范式速览（1 分钟看懂）

**YOLO-Master-Loop** 是基于 Ultralytics 非侵入扩展的 **单帧权值共享循环（Recurrent Test-Time Compute）实时开放世界检测框架**，核心创新模块包括：

1. **V3-SemFB（语义假设-残差闭环反馈）**：在权值共享循环块（`SharedLoopBlock` + `Step-Private BN` + `F0 Anchor Injection`）中引入 Top-4 语义残差反馈，支持推理期 `K=1 → 2 → 3` 零额外参数慢思考。
2. **统一 512 维单位超球面 $\mathbb{S}^{511}$**：全 6 档模型视觉头输出统一 L2 归一化至与冻结 `MobileCLIP2-B` 文本空间对齐的 512 维单位超球面，同时支撑：
   - **Mode A（开集未知类检测）**：`loop_geo` 类别无关前景分支 + 零参数动力学不确定性（已知类能量收缩 $\Delta E > 0$，未知类抗同化 $\Delta E_{\text{unk}} \le 0$）。
   - **Mode B（开放词汇检测）**：`RepRTA` 零推理开销残差文本适配器 + **零训练、0.0M 额外参数 Visual / Hybrid Prompt**（稳定带来 `+2.0%~+2.9% AP`、`AP_r +5%~+7%`）。
3. **RDD（Recurrent Dynamics Distillation，循环动力学蒸馏）**：旗舰 `Ultra (119.6M)` 直接免适配器跨档位蒸馏 `L320 / M / S / N`，在教师前景门控（$O_T > 0.25$）下同时迁移超球面终点嵌入、软化 Logit KL 与二阶循环动力学轨迹（Z-score $\Delta E$ + 步间漂移 $D$），推理 `0` 额外参数、`0` 额外延迟。
4. **全套 6 项训练 SOTA 杠杆**：`1:1` 均衡集（`47% GoldG`）+ 同义词安全语义难负样本（`--hard-neg-ratio 0.35`, `cos<=0.93`）+ `STAL` 小目标增强 + `ProgLoss` + `--multi-scale` + 差分学习率（`--backbone-lr-scale 0.2 --reprta-lr-scale 0.1`）+ `CS-SD` 跨步自蒸馏（`--lambda-distill 0.2`）。

---

## 二、代码、环境与共享存储地图

### 2.1 Git 仓库与环境
- **Git 分支**：`feat/yolo-master-loop-20261204`
- **Python / CUDA 环境**：`PyTorch 2.5.1+cu124` · `CUDA 12.4` · `cuDNN 90100`
- **依赖锁文件**：[requirements_a100_lock.txt](requirements_a100_lock.txt)
- **共享 VePFS 路径（若挂载同一存储，直接复用无需重下）**：
  - 代码目录：`/vepfs_comp_robot/comp_robot/home/xu.lin/codes/YOLO-Master-Loop`
  - 虚拟环境：`/vepfs_comp_robot/comp_robot/home/xu.lin/codes/.artifacts/yolo_master_coco_venv/bin/python`
  - 均衡数据集配置：`/comp_robot/home/xu.lin/datasets/o365_goldg_joint/o365_goldg_balanced.yaml`（`1,133,526` 图/epoch，`600,469 O365 + 7×76,151 GoldG = 47.0% GoldG`）
  - 离线文本原型库：`/comp_robot/home/xu.lin/datasets/clip_prototypes/`
    - 训练词表（45,216 短语）：`o365_goldg_joint_mclip2b.pt`
    - COCO 评测（80 类）：`coco_mclip2b.pt`
    - LVIS 同义词集成评测（1,203 类）：`lvis_mclip2b_syn.pt`
  - Apple MobileCLIP2 预训练骨干（已验证 100% 无损加载）：`/comp_robot/home/xu.lin/ckpts/MobileCLIP{2-S0,-S1,2-S2,2-S3,2-S4}/`

---

## 三、全 6 档模型家族配置总表

| 档位 | 部署参数量 | 视觉主干 | 通道 `C` | 模型 YAML（位于 `ultralytics/cfg/models/loop/`） | 同档位主要对标（LVIS Text / Visual） |
|---|---:|---|---:|---|---|
| **Nano (`N`)** | `4.3M` | `fastvit_t8` (timm) | `128` | `yolo_master_loop_fastvit_n_v3_semfb.yaml` | `YOLOE-26n (3.9M)`: `24.7 / 21.9` |
| **Small (`S`)** | `14.7M` | `MobileCLIP2-S0` | `256` | `yolo_master_loop_fastvit_v3_semfb.yaml` | `YOLO-Worldv2-S`: `24.4–26.2` · `YOLOE-11s`: `27.5/26.3` · `YOLOE-26s`: `30.8/28.6` |
| **Medium (`M`)** | `24.8M` | `MobileCLIP-S1` | `256` | `yolo_master_loop_fastvit_m_s1_v3_semfb.yaml` | `YOLO-Worldv2-M`: `31.0–32.4` · `YOLOE-11m`: `33.0/31.4` · `YOLOE-26m`: `35.4/33.9` |
| **Large (`L320`)** | `41.0M` | `MobileCLIP2-S2` | `320` | `yolo_master_loop_fastvit_l320_v3_semfb.yaml` | `YOLO-Worldv2-L`: `35.0–35.5` · `YOLOE-v8l`: `35.9/34.2` · `YOLOE-26l`: `37.8/36.3` |
| **XLarge (`X`)** | `68.4M` | `MobileCLIP2-S3` | `320` | `yolo_master_loop_fastvit_x_v3_semfb.yaml` | `YOLOE-26x (55.2M)`: `40.6 / 38.5` |
| **Ultra (`U`)** | `119.0M` | `MobileCLIP2-S4` | `384` | `yolo_master_loop_fastvit_u_v3_semfb.yaml` | 旗舰档 / `Grounding DINO-L (341M, 33.9%)` / **`RDD` 全系教师** |

---

## 四、截至 2026-12-10 已完成实验总账（实测数据）

### 4.1 Mode B 开放词汇检测（Phase 1 旧 `20% GoldG` 基线 + `Ultra E05` 突破）

| 模型 & 权重路径（相对 `runs/loop_ov/`） | ZS-COCO (`K=2`) | LVIS Text (`K=1`) | LVIS Text (`K=2 Syn`) | LVIS Hybrid (`K=2`, 0 额外参数) |
|---|---:|---:|---:|---:|
| **`S (14.7M)` E20**<br>`v3_fastvit_s0_semfb_goldg_stratified_20e/epoch_020.pt` | `39.22%` (`124.7 FPS`) | `21.25%` | `22.56%` (`obj_cls`) | **`24.57%`** (`+2.01%`, 超越 `YOLO-Worldv2-S 24.4%`) |
| **`L (39.5M)` E10 峰值 / E25**<br>`v3_fastvit_s2_m_goldg_stratified_25e/` | `43.04%` → **`43.55%`** | `24.62%` (E25) | `26.87%` (E10) / `25.31%` (E25) | **`28.71%`** (E05) / `28.21%` (E25, `+2.90%`) |
| **`Ultra (119.6M)` 仅 5e**<br>`v3_fastvit_u_s4_goldg_sota_20e/epoch_005.pt` | **`43.69%`** (`AP_l 62.26%`) | `28.34%` | **`29.77%`** (`--score-mode cls`, `AP_r 25.54%`) | **`32.36%`** (**`AP_r 31.60%`** `/ AP_c 32.66 / AP_f 32.23`) |

> **关键发现（已通过消融坐实）**：
> 1. **为何必须切换 `o365_goldg_balanced.yaml`（`47% GoldG` 1:1）**：旧 `o365_goldg_joint.yaml` 仅含 `20% GoldG`，导致 `L 档` E10→E25 期间 `ZS-COCO` 涨到 `43.55%` 但 LVIS `AP_r` 遗忘掉点 `-4.02%`。
> 2. **零训练推理打分最优解（`--score-mode cls`）**：在 `Ultra E05` 上实测，`obj_cls (29.46%)` → `obj_sqrt_cls (29.66%)` → **`cls (29.77%, AP_r +1.06% 到 25.54%)`**。后续所有 Mode B LVIS 评测统一启用 `--score-mode cls`（`obj` 仅用于 Mode A 开集未知类检测）。

### 4.2 Mode A 开集未知类检测 300e 三路消融（已完整收口）
- 权重位置：`runs/loop_final_300e/`（`val2017_open`, 5,000 图, `K=2`）
- **`Ours-F (loop_geo)`**：`mAP50-95 38.13%`, `U-Recall 24.66%` (`K=3: 26.74%`), `A-OSE 177`, `WI 0.0159`, `S_unk AUROC 0.6452`, **`ΔE_unk = -0.0049`**（唯一满足未知类抗同化动力学签名）。
- **`PROB (ema_soft)`**：`mAP50-95 39.87%`, `U-Recall 24.57%`, `ΔE_unk = +0.0319`。
- **`Standard BCE`**：`mAP50-95 43.42%`, `U-Recall 28.38%`, `Obj(U) = 0.135`（严重压制未知前景）。

---

## 五、当前在跑任务与合作者接手分工

### 5.1 正在 16×A100 上收尾的 Phase 2 任务（预计周五 12-11 晚间完赛并自动评测）
- **Phase 2A (`Ultra 119.6M`, `1:1` 均衡集 12e)**：`runs/loop_ov/v3_fastvit_u_s4_goldg_balanced_12e/`（从 `E05` 热启动，完赛后自动产出 `eval_final/`，其 `epoch_012.pt` 将作为 Phase 3 & 4 的 **`RDD` 旗舰教师**）。
- **Phase 2B (`XLarge 69.0M`, `1:1` 均衡集 15e)**：`runs/loop_ov/v3_fastvit_x_s3_goldg_balanced_15e/`（完赛后自动产出 `eval_final/`）。

### 5.2 合作者可直接接手的一键实验清单（Phase 3 & Phase 4）

所有启动脚本均已提交至仓库 `scripts/loop_experiments/`，均支持环境变量覆盖（`REPO` / `PY` / `DATA_YAML` / `PROTO_PT` / `NPROC`）：

```bash
# 1. 拉取最新协作分支
git checkout feat/yolo-master-loop-20261204 && git pull

# 2. Phase 3A：训练 Medium (24.8M, MobileCLIP-S1) + Ultra RDD 蒸馏（8×A100, batch=192, 15e）
bash scripts/loop_experiments/run_phase3_m_rdd.sh \
  runs/loop_ov/v3_fastvit_u_s4_goldg_balanced_12e/epoch_012.pt

# 3. Phase 3B：训练 Large-320 (41.0M, MobileCLIP2-S2, C=320) + Ultra RDD 蒸馏（8×A100, batch=160, 15e）
bash scripts/loop_experiments/run_phase3_l320_rdd.sh \
  runs/loop_ov/v3_fastvit_u_s4_goldg_balanced_12e/epoch_012.pt

# 4. Phase 4A：训练 Small (14.7M, MobileCLIP2-S0) + Ultra RDD 蒸馏（8×A100, batch=256, 15e）
bash scripts/loop_experiments/run_phase4_s_rdd.sh \
  runs/loop_ov/v3_fastvit_u_s4_goldg_balanced_12e/epoch_012.pt

# 5. Phase 4B：训练 Nano (4.3M, fastvit_t8) + Ultra RDD 蒸馏（8×A100, batch=256, 20e）
bash scripts/loop_experiments/run_phase4_n_rdd.sh \
  runs/loop_ov/v3_fastvit_u_s4_goldg_balanced_12e/epoch_012.pt
```

### 5.3 统一 5 路并行评测命令（所有档位通用）
每训练完一个检查点（如 `epoch_005.pt / epoch_010.pt / epoch_015.pt`），直接用下面一行命令在 5 张卡上并行跑完 **ZS-COCO (`K=2`) + LVIS `K=1/2/3` (`--score-mode cls`) + 零训练 Visual/Hybrid Prompt (`K=2`)**（约 3–5 分钟）：

```bash
# tier 可选: n | s | m | l | l320 | x | u
bash scripts/loop_experiments/eval_all_benchmarks.sh \
  m \
  runs/loop_ov/v3_fastvit_m_s1_goldg_balanced_rdd_15e/epoch_015.pt \
  runs/loop_ov/v3_fastvit_m_s1_goldg_balanced_rdd_15e/eval_e15
```

---

## 六、必读避坑指南（血泪经验）

1. **禁止多机同时首次建缓存**：`o365_goldg_balanced.yaml` 对应的 `goldg/labels.cache` 已生成好；如果迁移到新数据集路径需要首次扫描构建 `.cache`，**务必先只启 1 台机器等它扫描 100% 落盘后再启第 2 台**，否则并发写会触发 `EOFError: Ran out of input`。
2. **禁止在 `Ultra (119.6M)` 训练同卡跑 Eval**：`Ultra` 8×A100 显存占用 `~61–63 GiB / 80 GiB`（多尺度峰值 `~72 GiB`），叠加 `eval_loop_zeroshot.py`（`~11 GiB`）会直接 OOM；务必等训练结束或使用空闲卡评测。
3. **LVIS 评测固定协议**：
   - 保持 `--conf-thresh 0.001`（提到 `0.005` 会掉 `1.05% AP`）；
   - 保持 `--max-nms 10000`（默认已对齐，兼顾速度与召回）；
   - Mode B LVIS 评测务必加 `--score-mode cls --lvis-minival --fixed-ap`。
4. **对比口径必须严格同档位**：汇报结果时严格按 `N / S / M / L / X / U` 同参数档位横向对比，不跨档位混排。
