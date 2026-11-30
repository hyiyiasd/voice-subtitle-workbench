# 安全说明

请勿在公开 Issue 中提交 API Key、未脱敏日志、私人媒体或字幕项目。

安全问题请通过 GitHub Security Advisory 私下报告；仓库地址确定后会补充直接入口。报告请包含受影响版本、复现条件、影响和可行的缓解方案。

官方构建只通过 GitHub Releases 发布。下载后应验证 SHA-256。未签名首版可能触发 SmartScreen，这不等同于文件已通过完整性校验。

GPT-SoVITS 的 PyTorch 权重会在本机反序列化，必须只选择可信来源的 `.pth` 和 `.ckpt`。配音 API 仅允许绑定 `127.0.0.1`，不得把它暴露到局域网或公网。
