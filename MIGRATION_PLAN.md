# 迁移实施记录

## 边界

所有新增文件位于本独立项目。旧工程只读。资源盘点不等于上传、内容校验或训练验证。
七组实验作为首期范围，Tier B/C 外部模型暂不作为最小启动链的必需资源。

## 第一步：资源清单（当前）

| 内容 | 发布去向 | 处理方式 |
|---|---|---|
| 七组实验源码、配置、Dockerfile、启动脚本 | GitHub | 在新工程实现，排除数据、权重、旧环境和历史输出 |
| 现有训练/推理/评估必需源码、DiffSynth | GitHub | 后续复制必要文件，保留许可证并记录源码 SHA256，避免嵌套仓库漏传 |
| before/after 图片和粗 mask | HF Dataset | 从实际 3Ddata/images 收集，优先仅打包 split 引用的文件 |
| train/val/test 英文清单及来源元数据 | HF Dataset | 保留精确划分和来源标识，打包后检查引用完整性 |
| 精确部件 mask | HF Dataset | 核查样本 ID 对应关系，不喂给测试期模型 |
| 基础训练缓存 | HF Dataset，可选 | 可重新生成，检查 schema、样本顺序、模型/文本/预处理版本后再声明可复用 |
| SCA-V2 相对明度旁路缓存 | HF Dataset，可选 | 与基础缓存一一对齐，用于参考组，SCA-V1 不读取它 |
| FLUX-Fill、VAE、T5、CLIP、两组 tokenizer | 官方模型仓库 | 固定远端 revision，核对布局与内容指纹，不默认重新发布本机底模 |
| 自有 SCA-V2 checkpoint | HF Model | 首期保留 epoch-19 和历史配置/运行记录，不上传全部 epoch |
| LPIPS 两份权重 | 资源下载配置 | 独立列出下载来源与校验信息 |
| Blender 原始资产、全量渲染中间产物 | 暂不迁移 | 当前七组训练不重新生成数据，不作为最小依赖 |
| 旧 Conda 环境 | 不上传 | 保存版本快照，后续构建 Docker 并验证依赖锁 |

大二进制当前仅统计文件数/逻辑容量，不进行全量哈希或反序列化。发布打包阶段计算逐分片 SHA256。
原始数据来源、缓存生成版本和资产 ID 要一并保留，便于后续资产隔离评估。

## 后续交付顺序

1. 完成资源盘点，核验英文 split 的图片/粗 mask 路径，记录旧代码和环境版本。
2. 在新目录实现相对路径配置、标准 manifest 转换、资源打包/校验；旧路径保持原样。
3. 复制必要训练和评测代码，固定依赖并实现 Dockerfile。
4. 实现 Bash 入口、预检与资源下载；HF repo/commit 未配置时明确报错，不回退到旧服务器路径。
5. 先完成 SCA-V1 五步训练、两样本推理、指标计算及恢复训练闭环。
6. 依次实现其余六组，逐组验证梯度、条件通道、缓存和噪声范围。
7. 新目录 clone + 空资源目录 + Docker + HF 下载进行干净复现，再验证目标 4090 显存和八卡通信。

完成各部分后报告结果，不把尚未验证的配置描述为已运行成功。

## 实现前需修正的约定

- 原规范的 20 epoch / 11,120 updates 来自旧进程配置，新八卡不能同时照搬，须统一有效 batch 与训练预算。
- ①用户原始需求是 RGB 硬涂，旧规范默认 Lab 仅替换色度；新配置须显式区分 `rgb_replace` 与 `lab_ab`。
- ④旧规范采用数值 Lab → 文本侧 token，是受启发的适配版本，不等于 ColourCrafter 原版 VAE 色卡序列。
- `SSIM_L_target` 旧规范实际与源图比较，命名和参考图须统一后再验收。
- 前两部分未运行 GPU 或 Docker 检查；第三部分运行结果单独记录。尚未上传任何 HF/GitHub 资源。

## 第二部分完成记录

已实现相对路径解析、原清单转换、tar 分片、逐文件/逐分片 SHA256 校验和换目录解包。
全量清单已验证 9801 条，源图片/粗 mask/目标图片引用完整；仅测试集 980 个精确 mask 存在。
按元数据派生的 asset_id 有 1285 个跨 split 重叠，保留原划分并记录告警，不静默重划分。
完成 8 项迁移单元测试；实际图片小子集打包/解包结果见 `reports/stage2_validation.local.json`。
未打包全量图片/缓存，未上传，未启动训练。完整操作见 `docs/DATA_PORTABILITY.md`。

## 第三部分：独立代码与容器

已复制训练、推理、评测必要代码与框架库，在新副本中取消旧绝对路径和隐式下载。
依赖快照固定 72 个包；基础镜像固定为 PyTorch 2.6.0 / CUDA 12.4 官方镜像 digest。
本机 Python 与 Docker 构建阶段均已通过导入、10 项路径/迁移单元测试、10 组旧模块自检、
三个底层 CLI 的帮助入口，以及 CIEDE2000 / scope / SSIM 基础自检。
容器 GPU 和 LPIPS 完整自检结果见 `reports/stage3_container/validation.local.json`。
没有加载完整 FLUX 底模、进行真实训练、验证优化器恢复或八卡通信。
下一部分实现统一 Bash 入口、资源准备与标准 manifest 适配。

## 第四部分：统一 Bash 入口和本地链路

已实现 build/check/smoke/prepare/plan/train/infer/eval/list 子命令，以及显式只读权重挂载。
当前仅有 SCA-V1 配置；smoke 是无完整底模的模块检查，真实五步训练留到第五部分。
标准 manifest 适配保留 sample_id；推理不读取 target_image/exact_mask。
HF 仓库尚未创建，远端下载需先填写 repo、固定 commit 与 SHA256；不伪造仓库或回退旧目录。
实际串联报告见 `reports/stage4_launcher_retry1/validation.local.json`；包含真实子集准备、重复校验、计划和 oracle 评测。
首次自检错误地假设完整渲染目标图背景与原图一致，现改用部件内 GT / 外部源图的诊断 oracle；初次日志保留。
训练、续训、多卡通信、24GiB 显存及真实 HF 下载均尚未验证。

## 第五部分完成：真实短训与单进程完整状态恢复

已在 GPU 1 完成 SCA-V1 五次真实更新、第三步恢复后两次更新、两张原分辨率图像推理及完整指标。
汇总见 `reports/stage5_training.local.json`，详细报告路径在汇总中记录。

- 21 项 CPU 测试和镜像内运行时检查通过。
- 两条缓存的 prompt、mask、分辨率核验通过；冻结 VAE 重算的源图/目标图 latent 最大误差均为 0。
- SCA-V1 参数 396800、DiT LoRA 参数 153157632；S_token 关闭，各步两组梯度均非零且有限。
- 第五步连续/恢复权重最大差值 0；AdamW 状态、调度器和后两步 loss 一致。
- 训练阶段峰值 allocated 14.802 GiB、reserved 16.418 GiB；推理阶段报告峰值 12.344 GiB。
- 两张真实推理结果已生成并评测。五步结果只验证工程链路，不用于方法效果比较。

显卡报告总显存约 48 GiB，运行时设 22 GiB allocator 预算；尚未实际验收物理 24 GiB 显卡。
外层命令会话曾返回 143，复查确认容器内五阶段均退出 0、最终 validation.json 为 passed，未重跑训练。
仅 cached smoke runner 支持本次完整状态恢复；原 train 后端的权重续训语义保持单独说明。
其他六组实验、正式长训、多卡恢复/通信、HF 发布和新机器干净复现仍待后续实现验证。

## 第六部分：① RGB 预涂色 baseline 与显存标定

新建共享 RGB 预处理，粗 mask 内硬覆盖 RGB，外部逐像素保留；训练和推理一致。
用冻结 VAE 重算独立条件缓存，保持目标 latent、文本 embedding 和 mask 通道不变。
真实五步更新、第三步恢复后两步、两图推理与完整评测全部退出 0；恢复权重差值为 0。
颜色 MLP 参数为 0，仅训练 153157632 个 LoRA 参数。27 项 Docker 内测试通过。

初始保留 10 个 single blocks 激活的设置在第二步触及 allocator 上限，日志保留。
改为 8 blocks、22.4 GiB allocator 预算后，训练 allocated 20.362752 GiB、reserved 22.041016 GiB，
按本容器 PID 过滤的 NVML 峰值 22.546875 GiB，达到单卡目标。
新增后台启动、状态查询及逐进程显存监控，不使用无效张量填充显存。

按用户确认，目标配置为每个实验全部八卡、实验依次运行，有效全局 batch=8。
八卡命令计划已检查，但物理 24 GiB、NCCL、正式八卡后端及全量缓存仍未完成实际验收。
五步结果仅用于工程闭环，不作为任何方法优越性的证据；后续逐一实现其余五组。

## 第七部分：② 在线文本编码器 LoRA baseline

使用原图像缓存，删除缓存文本条件，每步在线编码原始 HEX prompt。DiT r32 / lr1e-4，
T5 和 CLIP r16 / lr5e-5；冻结文本线性权重放 CPU，GPU 上以 BF16 计算，LoRA 保持 GPU BF16。
T5 q/k/v/o 共 96 处、CLIP to_q/to_k/to_v/to_out 共 48 处，base 和 LoRA dropout 固定为 0。
新增独立训练/推理入口、三份带校验的推理 bundle、完整状态恢复和八卡 rank 分片/同步分支。

32 项镜像内测试通过，覆盖 CPU 卸载前向/输入梯度等价、缓存文本污染隔离、双文本梯度、
三份权重完整性及八卡分片索引。真实单卡五步、第三步恢复两步、两图推理/完整评测全部通过。
恢复最大参数差值 0，优化器、调度器、loss 和三份导出文件一致；每步三组梯度均非零有限。

参数量：DiT 153157632、T5 12582912、CLIP 1179648；新增颜色 MLP 为 0。
7 个 single blocks 保留激活、22.4 GiB allocator 预算下，allocated 峰值 20.770148 GiB、
reserved 22.228516 GiB，训练进程 NVML 峰值 22.738281 GiB。详见 `reports/stage7_text_lora.local.json`。

新增 CPU 总内存、可用量和 cgroup 限制快照；用户未提供目标机器确切 RAM，不作假设。
全量 verified cache、正式长训、物理 24 GiB、实际八卡/NCCL、八进程 CPU 内存峰值仍未验证。
正式方法比较前需统一文本精度和数据采样控制；五步结果只代表工程闭环。
下一部分实现③ Paint-Anything-inspired 文本标签和高噪声纯色锚点。
