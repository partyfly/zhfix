# zhfix — 中文文稿校对

> Precision-first Chinese proofreading: rule-based lint + specialized models, with an optional LLM acting strictly as a grammar judge. Minimal span edits only — it never rewrites your prose.

给"自己动手写、写得快"的作者用的校对工具：**规则 + 专用模型先行，AI 只做终审**。
所有层的输出都是最小编辑（span edit），不产出整句改写，杜绝 AI 味渗入。

## 安装

```bash
git clone https://github.com/partyfly/zhfix && cd zhfix
pip install -e .          # Python 3.10+；依赖 torch / transformers / jieba
```

## 用法

### 网页（贴文字 → 原文标注 → 逐条接受/忽略）

```bash
zhfix-web                 # 默认 http://127.0.0.1:8765，--port 可改
```

启动后打开页面，粘贴文章点「检查」（或 ⌘⏎）：错误在原文中以彩色波浪线标注，
右侧卡片逐条「接受/忽略」，接受会即时改写全文并自动修正其余标注的位置，
改完「复制全文」拿走。拼写模型/语法模型/AI 终审/风格建议可在顶栏开关。

### 命令行

```bash
zhfix draft.md              # 规则 + 拼写模型（首跑下载 MacBERT4CSC ~400MB）
zhfix draft.md --no-csc     # 只跑规则，毫秒级，适合保存时自动跑
zhfix draft.md --no-style   # 不要风格建议
zhfix draft.md --pangu      # 建议中英文间加空格（默认关，尊重不加空格的行文习惯）
zhfix draft.md --json       # 结构化输出，供编辑器插件消费
zhfix draft.md --fix        # 自动应用确定性修复（半全角/重复标点/空格），备份 .bak
zhfix draft.md --threshold 0.95   # 提高拼写模型置信度门槛（更保守）
zhfix draft.md --cgec       # 加跑本地语法模型（见下文，默认关）
zhfix draft.md --llm        # 加跑 AI 终审（见下文）
```

（也可用 `python3 -m zhfix` / `python3 -m zhfix.web` 调用。）

分级：**错误**（基本确定）/ **提醒**（大概率，需人工确认）/ **风格**（排版建议）。
退出码：有"错误"级 finding 时为 1，可接 CI / git hook。

## 架构

| 层 | 内容 | 实现 |
|---|---|---|
| L0 规则 | 半/全角标点、直引号、全角字母数字、重复标点、编辑残渣、标点前空格、盘古空格、成对符号配对、叠字（的的/走了了）、重复词、的地得 | 正则 + jieba.posseg，确定性 |
| L1 拼写 | 同音/形近错字（反应→反映、一但→一旦） | MacBERT4CSC 直调 logits，softmax 置信度门控（默认 0.90）+ 白名单 + 误报类黑名单（人称代词性别、的地得、不止/不只） |
| L2 语法（可选） | 句内病句：搭配不当、成分残缺/赘余、语序、关联词、漏字多字 | ChineseErrorCorrector4-4B 量化版经 ollama 本地逐句推理，diff 出最小编辑 + 改写拦截 |
| L3 终审（可选） | 语病主力：杂糅、赘余、搭配、关联词、跨句代词一致性、英文拼写 | LLM 当裁判，三道防线保证最小编辑 |

设计原则：

1. **准确率优先**。个人校对工具误报几次就没人信了。规则对邻域做保守判断
   （半角逗号只在前字是中文时报；"得→的"只在前词是名词/代词且名词后即句尾时报，
   避开"气得脸都红了"类补语）。
2. **最小编辑，永不改写**。每层输出统一为 `(位置, 原文, 替换, 类别, 置信度)`，
   任何整句改写在结构上就进不了管线——这是防 AI 味的硬保证，不靠提示词自觉。
3. **Markdown 感知**。代码块、行内代码、URL、front-matter、HTML 标签、Obsidian
   嵌入一律屏蔽，用布尔掩码保偏移，所有位置直接对应原文件行列。
4. **白名单**。白名单里的词模型永不触碰（专有名词、个人术语），一行一个；
   默认用包内 `zhfix/whitelist.txt`，CLI 可用 `--whitelist` 指定自己的。
5. **人在环内**。默认只报告不修改；`--fix` 仅应用确定性类别，模型建议永不自动应用。

### L3 AI 终审的激活（一次性，三选一）

1. Claude Code CLI 并登录（走订阅）：`npm install -g @anthropic-ai/claude-code && claude`
2. `export ANTHROPIC_API_KEY=...`（直连 Anthropic API）
3. `export ZHFIX_LLM_CMD='...'`——任意命令，stdin 进 prompt、stdout 出回答，可接本地开源模型

默认模型 **opus**，`ZHFIX_LLM_MODEL` 可换（CLI 路径用别名 opus/sonnet，API 路径用完整模型 id）。

三道防线（[zhfix/llm.py](zhfix/llm.py)）：模型返回的片段必须在原文**唯一命中**才锚定；
锚定后掐掉公共前后缀只留**最小编辑核**；编辑核超过 20 字视为改写**直接丢弃**。

**提示词实测（2026-07，2700 字真实科技文章，10 处人工确认语病作标准答案）**：
提示词 = 正面类别各配例 + 反面违规清单各配例（同义替换/口语风格/结构调整）+
"语文老师会判错才报"锚点。结果：Opus **10/10 召回、0 违规**（另抓到"作为…"主语
悬空等有效额外项）；Sonnet 9/10、1 条越界删词。两轮迭代验证：往类别里补通用
校准例可以精确补齐漏报类型——发现它漏了某类错，加一个例子就能修。

### L2 本地语法模型的安装（一次性，可选）

```bash
ollama pull hf.co/mradermacher/ChineseErrorCorrector4-4B-GGUF:Q5_K_M   # 约 2.9GB
```

模型是 2026 ACL 的 CGEC SOTA（NaCGEC/CSCD 双榜），RL 训练时专门抑制过度纠正。
本地防线：相似度 < 0.7、单句改动 > 10 字或 > 2 处 → 整句丢弃；纯标点/纯英文改动
不作为建议；白名单词不许碰。换模型用 `ZHFIX_CGEC_MODEL`，ollama 地址用 `ZHFIX_OLLAMA`。

**实测结论（2026-07，同一篇文章）**：该模型对考试型病句短句有效（能精准删
「大概…7月份左右」的冗余），健康句零过度纠正；但对长句、科技词汇语域的真实语病
召回接近 0，且会对域外词起疑。基准 SOTA ≠ 实战，故**默认关闭**。
写作类文稿的语病主力建议用 L3 AI 终审；本层适合病句特征接近考试语料的文本。

## 回归测试

[examples/sample.md](examples/sample.md) 是带标准答案的样张：上半部分是各规则的
应抓正例，下半部分是"不应误报"陷阱区（词边界合法叠字、补语从句、数字小数点、
成语、代码块等）。改规则后跑一遍，陷阱区必须零输出。

## License

MIT
