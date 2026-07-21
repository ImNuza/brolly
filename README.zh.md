# Brolly

在你自己的 Mac 上，几秒钟就找到需要的空镜（b-roll）。描述一个画面，或者指定某个人，Brolly 就会返回精确的片段，以及这些内容出现的具体时刻。一切都在本机运行：不上传、不注册账号、不联网、不按月付费。

> Brolly 基于 [sentrysearch](https://github.com/ssrajadh/sentrysearch) 构建，并额外加入了浏览器界面和人物搜索。完整鸣谢见 [基于](#基于)。

![Brolly](broll-landing.png)

## 功能简介

- **画面搜索**：用大白话描述你想要的镜头（例如「有人递过来一个箱子」「夜里河上的船」）。
- **人物**：用几张参考照片录入某个人，之后就能找到他/她出现的每一个片段，并定位到他/她出现在画面里的时刻。

此外还支持：以图搜片、对任意结果「找相似」、精彩片段、按拍摄日期和置信度筛选、按文件夹搜索、收藏与合集，以及完整的 CapCut（剪映）对接（把片段直接拖进去、发送到某个项目，或整个文件夹导出）。素材只需索引一次，之后即可即时搜索——即便索引还在进行中也能搜——而且任何内容都不会离开你的电脑。

## 快速开始

需要一台 Apple Silicon 芯片的 Mac（M1 或更新），内存 24GB 或以上，并已安装 Homebrew。

```bash
git clone https://github.com/ImNuza/brolly.git
cd brolly
./brolly.sh setup                    # 安装 uv、Python 3.12、ffmpeg 及依赖
cp brolly.conf.example brolly.conf   # 然后把 BROLL_FOOTAGE 设为你的素材文件夹
./brolly.sh index                    # 为素材建索引；首次运行会下载模型
./brolly.sh start                    # 在 http://localhost:8756 打开搜索界面
```

完整的操作说明，包括人物功能、更大内存 Mac 的模型选择，以及疑难排查，都在 [HOWTO.md](HOWTO.md) 里。

## 基于

Brolly 站在优秀的开源工作之上：

- **[sentrysearch](https://github.com/ssrajadh/sentrysearch)**（作者 ssrajadh）：Brolly 分叉自它的语义画面搜索引擎（本地 Qwen3-VL 向量化，配合 ChromaDB 向量库）。Brolly 是在其之上构建、聚焦空镜的网页应用，并加入了人物搜索。
- **[Qwen3-VL-Embedding](https://github.com/QwenLM)**（阿里云通义千问团队）：把视频画面向量化、供文字与图片搜索使用的本地模型。
- **[ChromaDB](https://github.com/chroma-core/chroma)**：本地向量库。
- **[InsightFace](https://github.com/deepinsight/insightface)**：人物功能所用的人脸检测与识别（buffalo_l 模型包），通过 **[ONNX Runtime](https://github.com/microsoft/onnxruntime)** 运行。
- **[FastAPI](https://github.com/fastapi/fastapi)** 与 **[ffmpeg](https://ffmpeg.org/)**：本地网页后端与媒体处理。

## 许可证

Brolly 自身代码遵循 [LICENSE](LICENSE) 中的许可证。有一点需要知道：InsightFace 的 **buffalo_l** 预训练人脸模型仅授权用于**非商业研究用途**。用于个人和内部、处理你自己的素材完全没问题，但如果要把 Brolly 用于商业产品，则需要先替换或重新授权这些人脸模型。