# 长时会议流式语者识别与最近五轮修正

工程版 1.0 · 2026-12-22 · 单路 16 kHz PCM · 有限回看 · 优先控制错归与声纹污染

## 1. 设计结论

**把实时显示、结果冻结、声纹写入分成三次决策。** 在同一会议的原始时间轴上并行运行 Interleave ASR 和 Nemotron-3 Diarization。ASR 给每个字词的起止时间和换人标记。Nemotron 提供局部槽位的活动、独说和重叠证据。ResNet34-LM 负责关联会话级身份。有冲突时再用已有的 compare_speaker 双向音频判同。最近五轮共同求解，只有冻结结果能贡献长期声纹。ASR 的 KV 滑窗不再承担身份记忆。

本工程提供可运行的状态机、模型适配器、会议事件接口、历史声纹重建、回放和评测。方法中的权重与新增门限是工程初值。未取得现场模型、私有代码和标注会议，无法给出线上准确率、运行时延或最优阈值保证。现场已有模型建议走私有适配器，最大限度保持特征分布与原实现一致。

```mermaid
flowchart TD
    P[连续单麦 PCM] --> A[Interleave ASR]
    P --> N[Nemotron 流式活动矩阵]
    A --> W[按字词与换人点切分]
    N --> W
    N --> Q[独说与重叠判定]
    W --> Q
    Q --> R[ResNet34-LM 声纹]
    B[会内全局声纹库] --> S[候选匹配与复核]
    R --> S
    S --> D[五轮联合解码]
    W --> D
    D --> U[修订事件]
    D --> F[冻结最旧一轮]
    F --> M[会议记录]
    F --> H[独立证据复查与提纯]
    H --> B
```

### 三个不同的编号

| 对象 | 例子 | 有效范围 | 使用原则 |
|---|---|---|---|
| Nemotron 输出槽位 | 0 至 7 | 当前音频流 | 用于短时连续性、重叠和补切，跨长停顿需重新找人 |
| 候选簇 | ~8.0 | 五轮草稿与会内待确认池 | 禁止作为最终标签或实名 |
| 全局身份 | G0002 或预注册的人员编号 | 单场会议 | 退出 ASR 上下文后仍保留。匿名编号只表示同一发言人 |

八路活动输出限定了局部模型的表达能力。外部身份表可累计更多先后发言者，但无法挽救所有槽位碰撞，更不能保证九人同时讲话时分清每个字。单轨混叠而 ASR 仅给一串字词时，若证据不足就保留 UNKNOWN。系统不会凭口音、文本或发言顺序猜测姓名。

## 2. 流式时间轴与提交语义

- PCM 为单声道 16 kHz float32，范围 [-1,1]。全程使用同一个采样原点，区间左闭右开。ASR 可对音频做增强或 VAD，但必须还原到原始时间轴。不能移除静音后直接拿压缩时间与原 PCM 对齐。
- Nemotron 使用本地 Transformers 处理器的分块长度和起点，每会话独立缓存。默认 low_latency。每帧 160 个采样点，输出按通道分别 sigmoid，禁止 softmax。仅追加新输出帧，输入的右上下文不重复计数。最后一块需 flush。EOS 检查两路时长差是否超出 10 ms。
- 每个含字词的新 ASR 结果占一轮。WAIT 或空列表不占轮。轮号严格递增，轮内允许多次换人。系统接收**已确定文本的增量**，不接受上游重发整段前缀或修改旧字词。若上游会改字，需先用上游稳定 word_id 去重并划定文本提交点。标点贴在有时长的字词上，英文空格保留在 text 内。
- 当已有 R1 至 R5 时，R6 到达先用 R1 至 R5 及已经可用的音频证据冻结 R1，再加入 R6，求解 R2 至 R6。R1 最多获得后四轮文本证据。严格限制修正范围时，不能等到看到 R6 的文本才回头改 R1。音频与 ASR 回调独立，五轮不等于五秒。
- 每次收到新活动、ASR 结果或结束事件均可触发重算。活动不足的片段先标 missing。若冻结时仍无活动信息则输出 UNKNOWN，后续禁止补改。若业务存在连续瞬发多轮，建议由上游按实际音频块组织结果，监控冻结时 missing 占比。
- 返回事件按 meeting_id、round_id、revision 去重，下游整轮替换 segments，禁止追加一份重复文本。最终事件只发一次。meeting_id 由调用方从会话路由附加。每个片段的 first、stop 是本轮原词序列的半开索引，原字词时间仍由 ASR 持有。
- 会议纪要只消费 final=true。对 uncertain、overlap、missing 保留时间戳和待核实标记，特别是“我来负责”“同意”等短句。已冻结 ID 不做事后全局别名替换。结束后如需全会离线重新归属，应另建版本，当前代码不改历史。

## 3. 快速对话与五轮联合求解

### 边界和音频样本分开处理

1. change=true 表示当前词之前换人。当 ASR 只说“换了”时，在该词前切开，后面是谁由声纹与相邻证据决定。不要直接在两人间翻转。
2. Nemotron 的稳定独说槽位变化可补足 ASR 漏检。默认前后稳定段各至少 200 ms，切换中点吸附到距离不超过 250 ms 的词间边界。已有 ASR 切点享有 60 ms 排序优先。一次声学变化最多消耗一个边界。跨轮比较上一段槽位与本轮首个稳定槽位。
3. 无标记且无声学切换时，停顿达到 500 ms 或跨词组合将超过 3 s 就另建分析片段。它们仍允许属于同一人。系统不把一个词切成两个人。若两路都漏掉同一个词内部的换人，当前机制无法复原。
4. 主通道至少 0.55 且其他通道均不超过 0.35 才取独说帧。重叠率按至少两路达到 0.55 的帧数除以有声帧数计算。超过 12% 的片段保留重叠标记并拒绝归属。取主槽位最长连续独说区，两端各裁 min(120 ms, 片段时长的 10%)。裁剪只影响声纹输入，不改变文字时间戳。
5. 净时长低于 400 ms 不单独提声纹。利用同槽位近期可靠身份或窗口内未来的清晰发言辅助，若距离接近的候选互相冲突则保留不确定。不能因为“嗯”夹在 A 的两句话中间就自动填 A。没有干净声纹的短句永不贡献样本。

### 声纹召回与排序

查询与所有历史身份做 L2 归一化后余弦比对，包含睡眠库，每个片段保留至多五个正式候选。保留旧算法的峰值与分档作为初筛，同时复核独立发言的一致性。

| 分支 | 原始余弦初值 | 约束 |
|---|---:|---|
| 已注册 | 0.60 | 至少 10% 尺度过线，保留固定注册锚点 |
| 会内活跃 | 0.50 | 距最近可靠活动少于 30 分钟 |
| 会内睡眠 | 0.60 | 不删除。达到时长边界后按睡眠分支处理 |
| 可能新人 | 低于 0.35 | 历史峰值和可信样本都未召回。累积净独说至少 2 s 后再评估 |
| 灰区 | 0.35 至本档接受线附近 | 优先复核，证据不足保留未知，避免把回归者重复建库 |

对某位候选，v 为查询对其多尺度向量的余弦数组，a 为对锚点的余弦，u 为对独立样本的余弦数组。TopMean 不足 k 个时取现有元素。所有系数均需开发集标定。

```text
R = 0.20 max(v) + 0.45 TopMean(v, 3) + 0.35 median(v)
T = 0.50 a + 0.50 TopMean(u, 2)
S = 0.40 R + 0.60 T
```

普通路径同时要求峰值达到本档门限 h，T ≥ h−0.06，S ≥ h−0.05，且无异常。峰值超中位数 0.20、过线比例不足（会内默认 30%）或预注册锚点偏低，均视为可疑。多尺度来自同一批录音，不能当成多份独立证据。

当首两名分差小于 0.06、与 ASR 换人冲突、首名不可靠或睡眠回归时，净时长至少 700 ms 可对前两名调用 compare_speaker。每次更新默认至多四次未缓存比较。返回 False 排除，None 不提供放宽证据，True 仍要求 T ≥ 0.35 且 S ≥ h−0.12。若两位合格候选仍接近且复核未唯一支持首名，保留未知。复核可影响归属，可疑样本仍不能直接更新正式库。单次低分也不会清空旧库。

### 固定窗口解码

每个片段候选集合包括可信历史身份、符合条件的临时簇、短时槽位提示和 UNKNOWN。对路径 y 最大化下式，用 Viterbi 回溯，并由反向最大分数计算各片段最优与次优路径的差距 gap。

```text
J(y) = sum_i log E_i(y_i) + sum_i transition(y_(i-1), y_i, change_i)
transition = 0.65 log [ (不同人时 p，同人时 1-p) / max(p,1-p) ]
```

普通匹配的 E 为 clip(0.50 + 2.25(S−h), 0.03, 0.99)，复核肯定时至少 0.90。基础 p 取双路换人 0.99、仅 ASR 0.95、仅声学 0.75、无边界 0.08。无切换但新身份证据很强时减少换人惩罚。仅 ASR 报切换且同人可信度、综合分均达到 0.80 并且独说比例至少 95% 时降低同人惩罚。与 UNKNOWN 相连的转移中性。E、p 和 gap 是解码权重与分差，不能作为对外置信概率。最近五轮可能包含多于五段，解码复杂度为 O(片段数 × 候选数²)，另有跨段证据收集成本。

## 4. 新人、长期记忆和提纯

### 新人登记

- 新人候选需要主槽独说比例至少 93%、重叠比例至多 2%，净样本至少 700 ms。更短的有效样本必须在相邻轮或片段找到同槽、无切换、间隔不超过 150 ms、余弦至少 0.60 的支持。
- 临时池按源时间累积，默认保留 120 秒的近期候选，最多 32 簇，每簇最多 8 条已冻结样本。加入已有簇要求对样本最小余弦大于 0.44 且中位数至少 0.56。相邻明确换人的片段不能直接并入前一候选。每次重算从已冻结池重建窗口内证据，避免同一声音每次刷新重复增加时长。
- 晋升只统计归属与候选一致且路径分差大于 0.35 的样本。净独说达到 2 秒后检查非重叠性。若仅一段，拆成两个互不重叠的半段复验。再用候选中心检查全库。配置了二次判同时，存在历史库就要求最近锚点明确判异。比较预算耗尽可导致延迟晋升。
- 后四轮能帮助当前短句预留稳定 ID。只有实际冻结的净证据也达到要求，才写入正式声纹。预留不保证未来一定入库。若后文翻转，历史冻结编号仍保留，可能产生孤立编号。应监控此类比例。
- 证据不足而已出窗口的新人发言最终为 UNKNOWN。后续建立 ID 也不越过五轮重写。若要求每一句必有名字，这一约束会牺牲短插话准确性。

### 正式库维护

正式身份保留注册锚点及最多 12 条独立会内样本，按相似度中心与近期样本选取。多尺度编码使用至多 15 秒拼接语音，计算整段及 1、2、3、4、5、6、8、10、12、15 秒的完整窗口均值。跳过不完整窗口与近似重复向量。15 秒恰好等于整段时复用整段。与原库的尾段处理和尺度去重可能不同，需回放重标门限。

已有身份的写入比展示更严格。要求一致的候选、gap > 0.50、独说至少 97%、重叠至多 2%、T 和 S 均至少 0.56、无可疑标记且名次分差达标。普通片段净长至少 1.25 秒。针对 1 秒 Interleave 块，700–1250 ms 允许走更严格分支，要求 T ≥ 0.68、S ≥ 0.65、独说至少 99%。相邻写入最少间隔 3 秒。每次重建以注册锚点或会内相似度矩阵行中位数最高的样本为中心，剔除余弦低于 0.45 的样本。无固定锚点时必须严格过半。保留上一版供单步回滚。高可信发言可刷新活跃时间，即使没有写入音频。

### 已污染历史库的处理

历史库需保留可追溯 PCM 或原录音时间索引。只有均值向量时无法拆出混入的说话人。先把存在问题的历史库与正常库隔离，用核实的注册片段或独立高纯片段建立锚点。历史音频走独立 Nemotron 实例，不能复用或倒退在线缓存。将原时间轴对齐的活动概率和 ASR 切换点交给 purify。

```python
from streamid import Clip, purify

# pcm16k 为浮点数组，长度为 160 的整数倍。p8 为对应的 [T,8] 概率。
clips = [Clip(start_ms=0, audio=pcm16k, probs=p8, changes_ms=(2000, 4000))]
bank = meeting.session.bank
report = purify(bank, "employee_17", clips, compare=compare_pcm)
if len(report["retained"]) >= 2 and "reason" not in report:
    updated = purify(bank, "employee_17", clips, compare=compare_pcm, apply=True)
    if updated["applied"]:
        revisions = meeting.session.refresh()
# 若质检回退，在下一次写库前执行 bank.rollback("employee_17") 后 refresh()
```

重新切段时剔除非独说帧、边界、过短片段。候选同时对比目标锚点和最相似竞争锚点。至少两段相互一致的保留证据才能替换会内样本，固定预注册锚点不变。报告中的 rejected 只列进入判同后被拒的片段，过短和非独说区域在前置过滤中跳过。没有可靠锚点或主簇已整体串人时，算法无法从错误标签中推断真实姓名，应重新注册。程序不会自动把剔除片段转移到另一人名下。

## 5. 安装与接入

### 快速自检

从解压后的工程根目录运行，推荐 Python 3.12。核心依赖为 NumPy 和 PyYAML。测试及评测另需 pytest 和 SciPy。没有深度学习依赖时，模型测试按条件跳过。

```bash
python -m pip install -e ".[test]"
python -m examples.demo
python -m streamid.evaluate demo_out/reference.json demo_out/events.jsonl
python -m pytest -q
```

模拟回放把身份编码进波形幅度，用固定的活动矩阵检查事件流，不能衡量声音识别质量。例中第 6 轮 300 ms 的“好。”最初为 UNKNOWN，收到下一句时变为临时候选 ~8.0，最终归到 G0002。两位发言者的 9 个模拟单元全部匹配。这个例子专门验证首句缺乏独立声纹时的预留和冻结逻辑。

### 模型加载

预先在本地准备 NVIDIA 模型目录、已有 .pt 和私有依赖。推理调用不从网络下载模型。使用匹配目标 CUDA 环境的 torch 和 torchaudio，同一套环境安装 Transformers。已有生产工程建议在独立虚拟环境验证。

```bash
python -m pip install -e ".[models,test]"
```

- 首选接入已加载的 EmbeddingModel、compute_fbank 和 compare_speaker。examples/private_backend.py 的 wrap 接受现有对象及两个音频回调。infer_pcm(model, x) 输入 16 kHz 浮点波形，内部沿用原工程提特征与网络调用，仅返回 256 维向量。若原模型使用 int16 刻度，需且只需一次幅度转换。不要重复计算 fbank。
- compare_pcm(a,b) 接收两个独立的单声道音频数组，返回 True、False、None。原方法已做双向拼接时只调用一次。若原方法是单向布尔判同，可使用 streamid.bidirectional 包装，两个方向不一致返回 None。若需分轨模型推理，复核要使用独立状态，不能向在线缓存追加历史音频。使用私有返回值前须明确语义，不能对非空元组直接 bool()。
- 备用 ResNet34LM.load(path,device) 支持可信 TorchScript 文件。普通 state_dict 须传 factory 构建**与训练完全相同**的网络并严格加载。默认 fbank 为 80 维、25/10 ms 汉明窗、幅值乘 32768、逐频带去均值。实际模型前端未见源码，请先在同一批 PCM 上对齐旧模型和新入口的向量以及配对分数。若不一致，优先复用原特征路径。TorchScript 在部分新版 torch 中已弃用，当前代码保留兼容入口。
- compare 缺失时，系统仍能运行纯声纹路径，没有音频复核放宽能力，新人也缺少二次判异保护。生产验收应分别记录是否启用。

### 现有流式服务

```python
from streamid import Meeting, Nemotron, Config
from examples.private_backend import wrap

# 以下四项由已有服务提供。references 是 {人员编号: 已核实的单人PCM}，可传空字典。
components = wrap(embedding_model, infer_pcm, compare_pcm, references)
diarizer = Nemotron.load("/models/Nemotron-3-Diarization", "cuda")
meeting = Meeting(diarizer, config=Config.load("speaker_rec.yaml"), **components)

# 分别在事件到来时调用，publish 表示现有业务的逐条发送或入队逻辑。
def on_audio(offset_samples, pcm):
    for event in meeting.audio(offset_samples, pcm):
        publish(event)

def on_asr(round_id, words):
    for event in meeting.asr(round_id, words):
        publish(event)

# 录音结束。允许最后一次 ASR 在此后到达。
def on_audio_end():
    for event in meeting.end_audio():
        publish(event)

# 确认 ASR 回调均已到齐后执行一次。
def on_asr_end():
    for event in meeting.finish():
        publish(event)
```

如果已有 Nemotron 服务，直接构建 Session(encode, compare, config)，分别调用 push_audio(pcm, start_sample)、push_activity(probs, start_frame)、refresh()、submit(round_id,words) 和 finish()。这里的 probs 是已去重、每 10 ms 一帧的 8 路概率，不能传 logits 或仅有起止区间的硬标签。refresh、submit、finish 的返回列表都要消费。这里的结果区间与 ASR 词绑定，原始无文本的声学区域由分轨服务保留。

每场会议一个串行执行器，可共享只读模型权重。音频、ASR、提纯、回滚按序排入同一工作队列。不要在麦克风回调中同步跑推理。此实现是同步算法库，服务端的队列、超时隔离、会话鉴权、断线恢复和消息幂等存储由宿主负责。推理异常时从可靠音频与事件日志重放，不要在已经部分推进的实例上盲目重试。线上应先压测重建多尺度库及二次判同的峰值开销，再做多会话批处理或异步重建。异步提交应核对库版本，避免旧结果覆盖较新的锚点。

### 可复现的真实会议回放

输入 WAV 必须是单通道 PCM16，速率 16000。ASR JSONL 按到达顺序记录。arrival_ms 表示回调时已收到的音频时长，允许尾部延迟。start_ms、end_ms 表示词的原始媒体时间。

```jsonl
{"round_id":1,"arrival_ms":1300,"words":[{"text":"开始","start_ms":40,"end_ms":800},{"text":"吧。","start_ms":800,"end_ms":1100}]}
{"round_id":2,"arrival_ms":1600,"words":[]}
{"round_id":3,"arrival_ms":2600,"words":[{"text":"好。","start_ms":1600,"end_ms":1890,"change":true},{"text":"我来。","start_ms":1890,"end_ms":2500}]}
```

把已有服务的模型初始化放进可导入的本地模块 company_backend.py，其 build(args) 返回前述 components。若没有此模块，且 .pt 确认为 TorchScript，可用第二条命令进行无私有复核的对照。两条命令二选一。

```bash
python -m streamid.replay meeting.wav asr.jsonl --plugin company_backend --nemotron /models/Nemotron-3-Diarization --device cuda --audit decisions.jsonl > events.jsonl
python -m streamid.replay meeting.wav asr.jsonl --resnet model/speaker_reco/voxceleb_resnet34_LM.pt --nemotron /models/Nemotron-3-Diarization --device cuda --audit decisions.jsonl > baseline_adapter.jsonl
```

一条可能的输出如下。revision 是本轮逐次递增的修订号。调试日志 decisions.jsonl 还记录原子段的切换来源、槽位、独说与重叠比例、路径差距、库版本和候选分数。每次重算都可能产生审计记录，只按 events 文件消费业务结果。

```json
{"round_id":3,"revision":2,"final":true,"segments":[{"first":0,"stop":2,"speaker":"G0002","status":"assigned","start_ms":1600,"end_ms":2500,"text":"好。我来。"}]}
```

## 6. 上线验收与可观测性

### 固定 ASR 的归属评测

为每个非空轮的每个 ASR 字词人工标注真实说话人。reference.json 以轮号的字符串为键，无法评分的词可填 null。尽量把真实重叠单独分桶并披露忽略比例。对于上面的输入，可使用下列示例标注。

```json
{"1":["A","A"],"3":["B","B"]}
```

```bash
python -m streamid.evaluate reference.json events.jsonl
```

工具对整场会议仅做一次匈牙利映射，避免切成短窗掩盖长时串人。accuracy 将 UNKNOWN 计错，coverage 为已归属比例，assigned_accuracy 只统计已归属部分，wrong_assigned 统计明确分错的字词。实名场景不能靠置换掩盖人名互换，需单看 exact_label_hits_no_permutation 与实名真值。工具不测 ASR 本身的插删替，也不代替帧级 DER 或 cpWER。真实会议要额外按时间标注语音活动才能算 DER。

### 对照实验

| 组别 | 变化 | 要回答的问题 |
|---|---|---|
| B0 | 旧系统原始分割和 max 余弦策略 | 真实业务基线 |
| B1 | 相同输入，接入字词换人和声学补切 | 快速换人的漏切是否下降 |
| B2 | 使用本工程，rounds 设为 1 | 单轮身份决策的表现 |
| B3 | 只把 rounds 调为 5 | 未来上下文的实际贡献 |
| B4 | 五轮并启用 compare_speaker | 灰区误认、重复建库和计算量的变化 |
| B5 | 同一份污染库，提纯前后分别回放 | 污染传播是否缓解 |

B0、B1 需接现场原实现，包中没有复制未知的私有逻辑。训练与调参时按会议及人员划分开发集和盲测集，保留真实回调顺序，不能把完整音频提前写入声纹库。对不同系统用相同 ASR 字词和同一批音频。分桶建议包括开头 30 秒高密度剪辑、短于 0.5 秒的应答、0.5–1.5 秒短句、三人快速切换、多人重叠、同音色、远场噪声、中英切换、超过 30 分钟回归以及九人以上先后发言。

额外记录下列业务指标。当前评测脚本提供字词级主指标，以下场景指标需要带时间与身份事件的现场标注。

- 错认率和 UNKNOWN 率一起看。关键行动项单独统计“错误绑定负责人”的比例。
- 回归保持率以离开 5、15、30、60 分钟为桶，检查回归后第一句和首个足量独说段是否仍是同一 ID。
- 新人首次正确确认所需时长、每人碎片 ID 数、错误合并人数、每小时重复建库数、进入正式库的异人音频时长占比。
- 展示到冻结的 P50/P95 时长、每轮修订次数、冻结后变更数、missing 率、复核触发率、队列峰值、GPU 显存与端到端实时系数。冻结后变更和重复写样本应为零。
- 首先对实际声纹前端标定各时长、噪声下的同人和异人分布。再扫 min_gap、novel、支持率、转移强度和写入条件，以错归代价高于拒识为原则，在约定覆盖率下选参数。对会议做配对 bootstrap 估计改进区间，避免一场超长演讲主导整体结论。

### 数据驻留与风险

此工程的临时声纹、音频环形缓冲、候选和正式会内库均驻留进程内，finish 后释放会话引用并清空环形缓冲。默认 120 秒 PCM 环形缓存约 7.68 MB，另有约 0.38 MB 活动矩阵、特征缓存、比较缓存、候选与每人独立样本。总内存随全局身份数增加。缓存时间需覆盖输入迟到及典型五轮跨度，超长 WAIT 前已提取的片段可以保留，未及时提取的原音频过期后不能再补取。现有私有工程是否另行落盘需审查其代码。宿主保留的录音、审计文件、回调对象和设备缓存不受本库释放控制。建议默认关闭明文审计，按授权、最小留存和会议隔离策略管理生物特征与文本。

### 代码位置与资料

| 文件 | 主要责任 |
|---|---|
| streamid/live.py | 统一实时入口、尾部处理 |
| streamid/models.py | 本地 Nemotron 流式分块与缓存、ResNet34-LM 前端、双向回调 |
| streamid/session.py | 环形缓存、候选池、五轮窗口、写库和修订事件 |
| streamid/decoder.py | 声学补切与序列解码 |
| streamid/bank.py | 余弦匹配、多尺度重建和版本回退 |
| streamid/purify.py | 历史录音重切、复核和提纯 |
| streamid/replay.py、evaluate.py | 因果回放和固定字词归属评测 |
| examples、tests | 私有模型桥接、模拟数据与自动化测试 |

官方资料用于核对模型接口和集成约定。五轮决策、匹配公式与门限由本方案设计。

- [NVIDIA Nemotron-3-Diarization 模型卡](https://huggingface.co/nvidia/Nemotron-3-Diarization)
- [NVIDIA ASR 集成说明](https://huggingface.co/nvidia/Nemotron-3-Diarization/blob/main/ASR_INTEGRATION_GUIDE.md)
- [WeSpeaker 参考工程](https://github.com/wenet-e2e/wespeaker)

本次验证为 CPU 功能测试。27 项通过。模型测试用随机初始化的一层 Nemotron 编码器与真实处理器，在三种流式模式下对比同一音频分 67 次输入与一次输入再由适配器分块的结果。另用模拟网络覆盖 TorchScript 和 state_dict 加载以及 Kaldi fbank。其余测试使用可控模拟声纹、分轨概率和判同回调。未随包分发任何模型权重、内部代码或真实录音。
