# LDDC 改造设计文档

## 1. 核心需求总结

1. **多方式音频输入**
   - 手动选择音频文件（支持 `mp3` / `m4a` / `wav` / `flac` / `ogg` / `opus` / `ape` / `wma` 等）。
   - 拖拽文件或文件夹到主列表。
   - 支持从 **foobar2000**（`foobar2000_playable_location_format` 二进制 MIME）与 **AIMP**（`ACL.FileURIs`）直接拖入曲目及 CUE 音轨。
   - 指定文件夹递归扫描音频文件并自动识别内嵌歌词状态（无歌词 / 普通歌词 / 逐字歌词）。

2. **灵活输出与时间戳保护**
   - 支持三种输出模式：仅输出同名 `.lrc` 文件、直接写入音频内嵌歌词、同时输出。
   - 写入内嵌歌词支持 **保留原文件修改日期**（`os.utime` 还原原始 `atime/mtime`），防止打乱按修改时间排序的音乐库。
   - 完善 `mp3`（ID3 USLT/SYLT）、`flac`/`ogg`/`opus`（Vorbis `LYRICS`）、`m4a`（MP4 `©lyr`）、`wav`（RIFF ID3 USLT/SYLT）、`wma`（ASF）标签读写。

3. **增强型 LRC 输出规范**
   - 原文使用增强型逐字格式：`[MM:SS.xx]<MM:SS.xx>字<MM:SS.xx>...<MM:SS.xx>`。
   - 翻译与注音使用与原文相同的行首时间戳 `[MM:SS.xx]`，**不做逐字标注**。
   - 语言自动分流策略：
     - **中文**：仅输出原文。
     - **英文**：原文 + 翻译。
     - **非中英文（日/韩/藏等）**：原文 → 翻译 → 注音。

4. **特色功能：版权/演职员信息智能整理 + 繁简转换**
   - 宽泛规则将歌词头尾信息分为三类：
     - `Level 0`：正文歌词
     - `Level 1`：核心信息（歌名-作者、作词、作曲、编曲）
     - `Level 2`：其余演职员信息（和声、录音师、混音、监制、弦乐、制作人等）及版权声明（著作权提示、平台声明、禁止翻录声明等）
   - 提供三种清理模式：**不修改（0+1+2）** / **保留核心信息（0+1）** / **仅保留歌词（0）**，并支持自定义正则扩展。
   - 集成 OpenCC 繁简转换：**不转换** / **转简体** / **转繁体**。

5. **歌词智能处理（版本校验 + 音频语音与响度逐字对齐）**
   - 当音频已含内嵌歌词并需升级为增强型 LRC 时，拉取多源多候选歌词，综合比对 **文本相似度**、**首句正文出现时间** 与 **时间戳跨度范围**。
   - 若所有爬取候选均不匹配（或无逐字版本），自动启动智能对齐管线：
     - 支持在设置中切换 **云端免费 ASR（必剪 Bcut / 剪映 Jianying）** 与 **本地模型（Faster-Whisper）**，并在云端不可用时自动降级。
     - 中文采用 **拼音模糊相似度** 动态规划对齐；英文采用 **音近编码 + 编辑距离** 动态规划对齐。
     - 匹配字直接采用 ASR 时间戳；短失配区间由前后锚点夹逼推断；连续多字失配结合 **音频响度包络与静音间隔分析** 分配到有声段与音节起音点。

---

## 2. 模块架构

- `archive/legacy_gui/`：归档原版 Qt UI 与旧 GUI 测试，供随时参考。
- `LDDC/core/`（核心保留 + 新增引擎）：
  - `api/lyrics/`、`api/translate/`、`decryptor/`、`parser/`：保留并复用成熟的多平台歌词爬取、解密与解析能力。
  - `song_info.py`：增强 WAV ID3 支持、foobar2000 拖拽解析鲁棒性、以及 `preserve_mtime` 原修改时间保护。
  - `processor/`（新增）：
    - `cleaner.py`：0/1/2 分级版权与演职员清理引擎 + 宽泛匹配规则。
    - `converter_zh.py`：基于 OpenCC 的繁简转换模块。
    - `enhanced_lrc.py`：语言自动检测与增强型 LRC 规范化渲染器（原文逐字、翻译/注音同时间戳非逐字）。
  - `smart/`（新增）：
    - `lyrics_verifier.py`：内嵌歌词与多候选爬取歌词的版本一致性校验器。
    - `audio_analyzer.py`：基于 FFmpeg / NumPy 的轻量级音频解码、RMS 响度包络、静音分句与音节起音检测。
    - `asr_engines.py`：统一 ASR 抽象，内置 **必剪（Bcut）**、**剪映（Jianying）**、**本地 Faster-Whisper** 三种引擎。
    - `aligner.py`：中英文拼音/音素模糊 DP 对齐 + 锚点插值 + 响度辅助逐字生成器。
    - `pipeline.py`：端到端单曲处理管线（爬取校验 → 必要时智能对齐 → 清理 → 繁简 → 增强型 LRC → 落盘/内嵌）。
- `LDDC/gui/`（全新 PySide6 + QFluentWidgets 重写）：
  - `main_window.py`：`FluentWindow` 主框架与主题管理。
  - `pages/workspace_page.py`：工作台（拖拽/选择/扫描导入、foobar2000 拖拽、批量处理、实时增强型 LRC 预览与候选切换）。
  - `pages/search_tools_page.py`：在线搜词与独立 LRC 清理/繁简对比工具。
  - `pages/settings_page.py`：Fluent `SettingCardGroup` 统一设置中心。
  - `components/`：自定义 Fluent 组件（`DropZoneCard`、`CandidateListWidget` 等，无原生 Qt 样式）。
  - `workers.py`：后台任务扫描与并发处理线程。

---

## 3. Fluent UI 设计原则

- 全程采用 `qfluentwidgets` 控件体系，不混入 Qt 原生样式。
- 三页职责完全正交（工作台 / 搜索与工具 / 设置），消除旧版多页功能雷同。
- 状态与标签保持克制简洁，避免括号堆叠和 `•` 分隔的长串拼接状态文本。
