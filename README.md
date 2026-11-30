# Voice Subtitle Workbench

Windows 优先、简体中文、解压即用的字幕工作台。项目采用 MIT License，官方构建仅通过本项目的 GitHub Releases 发布。

官方仓库：https://github.com/hyiyiasd/voice-subtitle-workbench

当前版本：`0.1.0` 开发阶段。媒体识别为原文 SRT、原文 SRT 翻译为中文 SRT、字幕编辑和质量检查已经形成闭环；ASR 模型和 GPU 运行包不会随源码或主程序 ZIP 分发，必须通过经过 SHA-256 校验的模型清单按需安装。

## 主要能力

- 直接拖入或选择 MP3、WAV、M4A、FLAC、MP4、MKV、MOV、WebM 等媒体，只加入任务队列，不会自动识别；通过开始识别、右键或批量操作手动启动。
- 可导入或直接拖入整个文件夹；任务树平时只显示文件名，处理期间才在文件名右侧临时显示一条很短的无文字进度条，当前阶段和百分比集中显示在中央详情区。
- 文件夹和媒体提供复选框，支持整组全选/取消后再排除单个文件；顶部提供识别、翻译、生成配音草稿和手动合并，按任务树顺序处理所有已勾选文件。
- 右键媒体可单独转文字、翻译或查看详情；双击会切换媒体，并在中央紧凑详情区显示处理阶段和进度。
- 识别入口统一为“开始识别”（工具栏、批量操作与任务右键一致）：未勾选“缓存情绪参考”时只输出原文 SRT，不分离音轨；勾选后额外分离并缓存配音用的原声参考，不自动翻译或配音。
- 支持 IndexTTS-2.5 双参考配音：目标音色 WAV 与逐句原声情绪分别输入，使用 CUDA/BF16 生成自然语速中文草稿，可试听、逐句重做，确认后再手动合并。
- GUI 不显示项目文件概念。识别完成立即生成原文 SRT；勾选已有原文 SRT 的任务并点击“开始翻译”后生成中文 SRT。
- 恢复游标、缓存和修订只保存在 `data/state/*.sqlite3` 内部状态中，不需要用户打开或管理。
- 新媒体状态默认不启用翻译；只有用户点击“开始翻译”后才创建 Provider、读取 API Key 并发起请求。
- 日语、英语和日英混合 ASR Provider 接口；支持 ReazonSpeech K2 与 faster-whisper 的本地实现。
- OpenAI 原生结构化输出，以及 DeepSeek、智谱、Ollama、LM Studio 和自定义 OpenAI-compatible 服务。
- GUI 将 SRT 自动生成到绿色字幕目录，文件名与原媒体相同；CLI 仍支持 SRT、VTT、ASS、TXT 和 JSON。
- 人工修改自动锁定，重新识别只保存候选，不覆盖锁定字幕。
- 模型进程与 GUI 分离；批次提交后可在模型崩溃或程序重启后恢复。

## 绿色目录

程序不使用 AppData。发布 ZIP 解压后，程序会在自身目录创建：

```text
data/
  config/
  models/
  cache/
  logs/
  temp/
  gpu-runtime/
  state/          # 软件内部恢复与缓存状态，不需要用户操作
  dubbing-drafts/ # 持久化逐句 WAV、完整中文声轨和混音草稿
  cache/dubbing/  # 原人声、背景声和逐句情绪参考缓存
  subtitles/
    原文/          # 与媒体同名的原文 SRT
    中文/          # 与原文 SRT 同名的中文 SRT
    双语/          # 与媒体同名的双语 SRT
```

目录不可写时程序会停止并提示移动位置，不会回退到系统盘。API Key 是唯一例外：它保存到 Windows 凭据管理器。

开发环境同样限制在仓库目录。所有 PowerShell 命令应先加载 `scripts/env.ps1`，它会把 Python、uv 缓存、临时目录和模型缓存指向 `.local`。

重新执行便携版构建时，脚本会先暂存并在构建后恢复 `dist/voice-subtitle-translator/data`。已经下载的识别模型、配置、字幕、缓存和配音草稿不会因更新而删除，也不会被打进公开 ZIP。

```powershell
.\scripts\bootstrap.ps1
.\scripts\test.ps1
.\scripts\run.ps1
```

系统无需预装 Python；`uv` 会将 Python 3.11 安装到 `.local\python`。
项目位于中文路径时使用非 editable 安装，避免 Windows Python 以系统代码页读取 `.pth` 路径。

## CLI

当前版本以 GUI 的两步 SRT 工作流为主。CLI 暂时只公开模型检查和下载命令；内部状态调试命令不作为用户工作流。

```powershell
. .\scripts\env.ps1
uv run --no-sync voice-subtitle-translator models list
uv run --no-sync voice-subtitle-translator models download silero-vad-v6
uv run --no-sync voice-subtitle-translator models download reazonspeech-k2-ja
```

便携 ZIP 中可直接使用 `vst-cli.exe` 执行同样的命令，无需安装 Python。

## 模型与硬件

- 日语轻量首选：ReazonSpeech K2 日语模型，约 153 MB，无需独立显卡。
- 日语高质量首选：Kotoba-Whisper v2.0 Faster，约 1.41 GB，针对日语蒸馏并可直接使用 CTranslate2 GPU 推理。
- 快速预览：faster-whisper `tiny`，约 75 MB，体积最小但准确率较低。
- 低配置日常使用：faster-whisper `base`，约 141 MB。
- 通用均衡推荐：faster-whisper `small`，约 464 MB。
- 复杂音频和正式字幕：faster-whisper `medium`，约 1.43 GB。
- 完整质量档：faster-whisper `large-v3`，约 2.88 GB，适合复杂日语、噪声和日英混说。
- RTX 3070 高质量高速档：faster-whisper `large-v3-turbo`，约 1.51 GB。
- ReazonSpeech NeMo v2 作为数小时日语长音频兼容计划展示；当前没有集成 NeMo/PyTorch 运行时，因此不开放下载或识别。
- 日英混合 ReazonSpeech K2 `ja-en` 目前只保留兼容条目，上游恢复稳定访问前不开放下载。
- GPU 推理提供 RTX 50 系推荐、RTX 20/30/40 系均衡、FP16 高精度、BF16 实验和 CPU INT8 档位；RTX 5070 默认推荐 `int8_float16`。
- VAD、ASR、本地翻译和 GPU 运行包均按需安装，不进入 Git 或主 ZIP。

模型管理器只接受包含固定来源、版本、大小、许可证和 SHA-256 的清单。Silero VAD、ReazonSpeech K2 日语版、Kotoba-Whisper v2.0 Faster 以及六个 faster-whisper 模型已经固定到具体上游修订，可通过 GUI 或 CLI 按需下载并逐文件校验。模型列表提供简短推荐场景，选中后会显示更完整的语言、速度、精度、硬件需求和适用音频介绍。日英混合 K2 与 NeMo v2 只显示兼容计划，当前会安全地拒绝自动下载。

模型管理器会始终显示模型总目录和当前模型安装目录的绝对路径。自动下载失败时，错误窗口也会给出手动放置目录；用户可以自行复制模型文件到该目录，再使用“校验所选”检查文件完整性。

新增按需模型列表（打开列表不下载，点击“下载所选”并确认后才开始）：

- Anime Whisper CTranslate2 FP16：日语 ASMR / Galgame 识别，约 1.52GB，安装后可应用；不设置 initial_prompt，时间轴质量仍需实际验证。
- Qwen3-ASR 1.7B 日语 Anime/Galgame HF：约 4.10GB，包含专用 CTC v3 对齐头；已接入独立 PyTorch/Transformers 离线推理和字符级 CTC 时间轴。RTX 5070 使用 CUDA/BF16（不是 Whisper 的 INT8），任务结束或强制暂停后退出子进程释放显存。现有 v3 的帧分类分支同时区分静音、非语言发声和说话，按权重内的类别顺序解释结果；明确台词保留 CTC 字符对齐，再用邻近高置信说话区间保守细化句首/尾，不按字数均分时间。

对高覆盖率、无可靠说话证据的非语言发声片段，用检测到的区间显示 `...`，不虚构「啊/嗯」等台词，也不反复要求解码器生成文字。低置信片段仍执行正常识别；只有符号、漏识别或 CTC 对齐失败时明确提示复核并保留区间/片段时间，不伪造逐字时间。声音分类不等同情绪识别，也不保证检测正确；不删除或裁掉原音频。帧事件、对齐方式和警告保存到项目任务批次中，不替换现有识别权重、不新增对齐模型下载。仍使用现有 Silero VAD，但 Qwen 默认最长 12 秒分块（其他模型保持 25 秒）；低音量/非语言气声是否进入识别仍受 VAD 影响，需按实际音频评估。

Qwen 每次生成仍有 512 token 的有限上限，同时检查正常结束标记；恰好到达上限但已正常结束不误报。真正截断时仅将当前音频片段二分重试，保持完整 PCM 和绝对时间偏移，不加载新模型、不重跑成功的其他分支；递归最多四层，子片段最短约 1.5 秒。短片段仍超限则显示具体时间范围并失败，不接受截断父结果或半份成功结果；此前完成的其他片段保留。重试次数和对齐警告保存到该批次结果中。
- ASMR-Qwen3.5-9B 简中 v0.2：单独用于日文字幕翻译，提供 Q6_K（约 7.56GB，12GB 推荐）和 Q8_0（约 9.79GB，质量优先、显存余量紧）两个选项。权重存入 `data/models/translation/gguf/<模型ID>/`，下载后可主动“应用所选”。从“设置 → 本地 GGUF 管理”或“翻译服务设置 → 本地 GGUF 管理”进入；与“语音识别模型管理”严格分开。管理页同时递归显示 GGUF 目录中手动导入的 Sakura 等模型，支持刷新、打开文件夹和主动应用；已导入文件不冒充通过清单 SHA-256 校验。翻译下拉列表中未下载的模型会显示说明，但不能应用。

识别模型与翻译模型分别管理，不会互相替换。ASMR-Qwen 翻译使用单条 JSON 约束与 ID 校验，SRT 真实时间戳始终保留在程序中，不交给模型重新编排。Q6/Q8 均使用单并发、2048 上下文，不启用 MTP；实际显存包含缓存、缓冲及桌面占用，未经新权重的本机实测。权重下载支持断点续传、镜像回退和固定版本 SHA-256 校验，程序更新保留已下载数据。

本地 GGUF 翻译对纯标点（如 `...`、爱心）直接保留；整条只有明确的 `ん/ン`、促音和标点时保守转换为中文拟声，不向模型请求扩写，不把普通假名台词当成声音跳过。ASMR 模型响应先检查是否被输出上限截断，截断或格式无效时最多尝试三次，输出预算有上限并为 2048 上下文保留余量。使用轻度重复惩罚，失败后改用较高温度和逐步加强的 presence penalty，而非只扩大 token 上限；单句 JSON 字符串有宽松的源文相对长度护栏，同时拒绝达到护栏或明显放大的连续重复，不裁剪坏译文、不回填日文冒充翻译完成。原文中合理的重复拟声仍保留。所有尝试均保留用户提示词和严格单条 ID 验证，不接受空译文、漏条或合并结果；仍失败时显示具体字幕序号，已完成译文不清空。失败日志只记录尝试次数、长度预算和原因，不记录字幕正文或模型原始回复。

Qwen3-ASR 独立运行环境位于 `data/runtime/qwen3-asr/`，不进入主 ZIP，不修改已有 Whisper、GGUF 或 IndexTTS 环境。安装命令：`powershell -ExecutionPolicy Bypass -File scripts/install_qwen3_asr.ps1 -RuntimeDirectory <程序目录>/data/runtime/qwen3-asr -UvExecutable <uv.exe路径>`；安装脚本只安装 Python 3.11.15、CUDA torch 2.8.0、Transformers 5.15.0 等依赖并验证 CUDA，不下载权重。便携包的脚本在 `_internal/scripts/`。运行环境安装并验证后，“语音识别模型管理”中的已下载 Qwen3-ASR 会显示“应用所选”，由用户主动应用。没有 CUDA 时不会偷偷退回 CPU；若明确选择 CPU 档位则使用 FP32。

模型下载遇到 SSL/EOF、连接中断、408/429 或 5xx 时，每个通道最多尝试三次，并重新建立 HTTPS 客户端；已完成且校验通过的文件直接复用，未完成断点在网络失败后保留。Hugging Face 不超过 1MiB 的 JSON/Jinja 等小文件可尝试固定修订的 raw 地址；若返回 Git LFS 指针则不写入断点，改用 resolve 获取真实文件，较大的 tokenizer JSON 与权重直接使用 resolve。旧的指针断点会隔离保留；416 时无 Range 重新获取当前文件，原断点保留至新文件校验成功，不重下其他已完成文件。下载不关闭证书校验或绕过用户代理，窗口显示当前文件、通道、重试与校验阶段。

tiny、base、small 按“ModelScope 国内 CDN → `hf-mirror.com` → Hugging Face 官方源”的顺序自动尝试；Kotoba-Whisper v2.0 Faster 和完整 large-v3 按“`hf-mirror.com` → Hugging Face 官方源”的顺序尝试。所有通道都固定到已核对的模型修订；镜像只作为传输通道，模型来源、文件大小和 SHA-256 仍以官方清单为准。镜像返回不同内容时程序会删除临时文件并尝试下一通道，所有通道均失败才会报错。medium 和 large-v3-turbo 在国内镜像连通性完成验证前仍只使用官方源。

媒体音轨优先由便携版 FFmpeg 标准化；开发构建尚未提供经过供应链审计的 FFmpeg 时，会使用随 faster-whisper 安装的 PyAV 运行库解码常见音视频格式。播放器优先使用 libmpv；便携包中未提供 libmpv 时，自动使用 Qt Multimedia 播放音视频。

GPU 设置可按需下载 NVIDIA 官方 CUDA 12.9、cuBLAS 12.9 和 cuDNN 9.24 绿色运行库，下载量约 1.27 GB，保存到程序旁 `data\gpu-runtime`，不进入 Git 或主 ZIP。下载按“清华 PyPI 镜像 → 阿里云 PyPI 镜像 → 官方 PyPI”的顺序自动回退，所有通道共用固定文件大小和 SHA-256 校验。设置页始终显示 DLL 保存目录的绝对路径，失败时列出手动放置目录和必需文件名。来自 NVIDIA 的软件包会保留 NVIDIA Proprietary Software 许可文件。GPU 初始化失败时会显示中文说明，不会静默改用 CPU。

主工具栏只保留“开始识别”和“开始翻译”。添加媒体、导入文件夹和打开字幕文件夹位于“文件”；批量操作、暂停和字幕检查位于“处理”；模型、GPU 与翻译服务位于“设置”。GUI 不提供手动导出按钮，识别与翻译成功后自动写入同名 SRT。

“任务队列”和“翻译上下文”可以通过标题栏关闭。关闭后可在顶部“窗口”菜单重新显示，也可使用“恢复默认布局”同时恢复左右两个面板。

## 翻译、隐私与联网

字幕被当作不可信数据，和系统翻译指令分开传递。返回结果必须覆盖完全一致的稳定字幕 ID；缺失、重复和未知 ID 会导致批次缩小并重试。

使用远程翻译服务时，字幕、提示词、标题、背景、人物关系和术语可能发送给界面显示的服务商。只有用户勾选文件并点击“开始翻译”时才会发送这些数据；识别不会自动调用翻译服务。离线模式下，程序禁止远程 HTTP 请求；已下载的本地模型仍可使用。

在 GUI 的“翻译服务设置”中可选择 OpenAI、DeepSeek、智谱、Ollama、LM Studio 或自定义 OpenAI-compatible 服务。设置页可以输入一句测试内容并真实调用接口，成功时弹窗显示模型输出，失败时显示 HTTP 状态和服务返回原因。DeepSeek 默认使用 `https://api.deepseek.com` 和 `deepseek-v4-flash`。

媒体加入任务树后不会自动处理。勾选文件并点击“开始识别”后固定生成原文 SRT，不会自动调用翻译 API；再次勾选已有原文 SRT 的媒体或直接拖入的 SRT，点击“开始翻译”后生成同名中文 SRT。任务异常时可通过“处理 → 强制暂停”终止当前模型/API 请求并清空尚未开始的队列。

翻译后，可从右侧“翻译上下文 → 核对翻译”、工具栏“核对翻译…”或字幕右键进入语义复核。扫描只标记可疑句；有原媒体和另一已安装日语模型时，可局部复识别并比较中文，也可只重译。复核使用当前翻译服务；远程模式仅发送相关字幕文本，不发送音频。采用结果才写入中文 SRT，日文如有改动另存至 `data/subtitles/校对原文/`，原始 SRT 和时间戳不变。

DeepSeek 字幕翻译默认关闭思考模式并启用 JSON 输出，避免普通翻译批次进行不必要的高强度推理。

API Key 不写入项目、配置或日志，只保存在 Windows 凭据管理器。Token 和费用信息均为估算，实际账单以服务商为准。

## 架构

```text
PySide6 GUI / CLI
        │
        ├── SRT workflow ── 原文 SRT → 中文 SRT
        ├── Internal state ── data/state/*.sqlite3（恢复与缓存）
        │
        └── Pipeline coordinator
                 ├── VAD worker
                 ├── ASR worker
                 └── Translation worker
```

模型工作进程不直接写项目。每个批次成功后，主进程用一个数据库事务保存结果和恢复游标。

## 构建便携 ZIP

```powershell
.\scripts\build.ps1
```

构建采用 PyInstaller `onedir`，然后生成 ZIP 和 SHA-256。正式 Release 还必须提供经过审计的 LGPL FFmpeg/libmpv 二进制、对应源码获取方式、构建参数、SBOM 和第三方许可证；供应清单未完成时不得发布。

首版未签名，Windows 可能显示 SmartScreen 提示。请只从 GitHub Releases 获取，并对照同一 Release 中的 `.sha256` 文件：

```powershell
Get-FileHash .\voice-subtitle-translator-0.1.0-windows-x64.zip -Algorithm SHA256
```

## 配音实验功能

自然语气优化：默认开启“连贯短句配音”，只合并紧邻（间隔不超过 200ms）的未完句，最多 3 条 / 10 秒 / 60 字，明显句末、独立拟声或显式角色标签处分开。不识别角色或细腻情绪，混合角色场景请关闭此选项。原 SRT 与时间戳不改，声音按组起点对齐，组内允许自然节奏；不是逐字强制对齐。字幕右键重做时仅重新生成所在短句组，其他组不变。设置中可关闭以恢复逐条生成。

情绪参考只在当前字幕/短句组范围内加极短边缘，不再机械向两侧补足 3 秒；使用相对 RMS 检查并收紧首尾近静音（不是情绪分类或语音识别），保留低音量参考，参考过短/近静音时记录回退提示。先按自然语速生成，超时最多原生加速 1.20 倍，不拉慢填时间；组末仍放不下时阻止正式合并。新策略指纹与旧草稿不同，旧音轨保留，但需要重新点“开始配音”生成新版草稿。未下载新模型或启用额外 QwenEmotion；仍使用目标音色 WAV＋独立原声音频情绪参考，不能保证精确复刻日语语调、气声和呼吸。

当前配音后端为 IndexTTS-2.5，人声/背景分离使用独立 Demucs。设置中选择 IndexTTS 运行目录、基础模型目录与 3–15 秒目标声音 WAV，可调整原声情绪强度并使用独立日语情绪 WAV 试听。旧 GPT-SoVITS API、权重切换接口和运行包下载入口已移除；已有权重文件、字幕与缓存保留，旧配音草稿会按引擎指纹失效。

Windows 上整个软件目录应使用纯英文路径（例如 `F:\tool\voice-subtitle-workbench`），避免原生文本处理库无法读取中文目录。IndexTTS 环境统一保存在软件的 `data/runtime/index-tts`，模型在 `data/models/tts/IndexTTS-2.5`，目标声音在 `data/voices`，分离模型在 `data/models/separation`，无需放在外部目录。独立环境不加载到 Qt 主进程，配音完成/强制暂停后关闭并释放显存。

可用 `scripts/install_index_tts.ps1` 安装固定源码版本及 CUDA 12.8/PyTorch 2.8 依赖，传入 `RuntimeDirectory`、`ModelDirectory` 和 `SeparationCache`；下载脚本记录官方模型版本并校验 LFS SHA-256。运行环境、模型、草稿和缓存不进入 Git 或主程序 ZIP。首次安装需联网，正常配音使用已安装的本地资源。

## 官方声明

> 本项目是免费开源软件，官方构建版本仅通过本项目 GitHub Releases 发布。请勿冒充官方、删除版权或许可证声明、捆绑恶意软件，或以“官方授权”名义误导收费。依据 MIT License，第三方可以复制、修改、再发布及收费，但必须保留版权与许可声明；任何第三方修改版均不代表作者立场。请通过 SHA-256 校验文件完整性。

作者：゚八奈見杏菜  
B站主页：https://space.bilibili.com/358626768
