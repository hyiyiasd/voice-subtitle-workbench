# 第三方组件说明

本文件不是法律意见。正式 Release 必须根据实际锁定版本生成完整清单。

| 组件 | 用途 | 许可证/要求 |
|---|---|---|
| Python | 运行时 | PSF License |
| PySide6 / Qt | GUI | LGPLv3/GPLv3 或商业许可；本项目采用可替换的动态库分发方式 |
| PyInstaller | Windows 打包 | GPLv2-or-later with bootloader exception |
| FFmpeg | 音频预处理 | 只接受未启用 GPL/nonfree 的固定 LGPL 构建，并提供对应源码与构建参数 |
| mpv/libmpv | 播放 | 只接受以 `-Dgpl=false` 构建的 LGPL 版本 |
| httpx | HTTP | BSD-3-Clause |
| keyring | Windows 凭据 | MIT |
| ReazonSpeech | ASR | Apache-2.0；模型以具体模型卡为准 |
| faster-whisper | ASR | MIT；模型以具体模型卡为准 |
| PyAV | 媒体音轨解码回退 | BSD-3-Clause；其二进制依赖仍须按实际 wheel 审计 |
| CTranslate2 | 推理 | MIT |
| Silero VAD | VAD | MIT |
| Anime Whisper / 社区 CT2 转换 | 可选日语音声 ASR | MIT；权重不随程序分发，按固定模型卡及上游数据条款使用 |
| Qwen3-ASR 日语 Anime/Galgame 微调及 CTC 对齐头 | 可选日语 ASR 与字符时间轴 | 模型卡标注 Apache-2.0，另需遵守上游数据授权；CTC 网络结构参考作者模型卡，权重不随程序分发 |
| PyTorch / Transformers / SoundFile | Qwen3-ASR 独立推理环境 | BSD-style / Apache-2.0 / BSD-3-Clause；CUDA 二进制另需遵守 NVIDIA 组件条款；不进入主程序 ZIP |
| ASMR-Qwen3.5-9B 简中 | 可选本地字幕翻译 | 模型卡标注 Apache-2.0；权重不随程序分发 |
| IndexTTS-2.5 | 目标音色/原声情绪双参考语音合成 | Bilibili IndexTTS 代码与模型许可证；附属模型按各自模型卡授权 |
| Demucs | GPU 人声与背景声分离 | MIT |
| py7zr | 固定运行包解压 | LGPL-2.1-or-later |

发布工作流必须从锁文件和供应清单生成 SBOM，并把各许可证全文复制到产物的 `licenses` 目录。
