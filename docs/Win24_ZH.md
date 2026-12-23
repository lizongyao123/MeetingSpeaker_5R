# Win24 实时五轮与 Nemotron 历史帧复判

本分支从 Win23 的 feature/streaming-evidence-5r 分出。原有 Meeting、Session、rolling 和 Win23 草稿脚本继续使用原入口。实时试验请显式使用 RealtimeMeeting 或 RealtimeSession。切回原入口即可整体回退。默认不开影子流和接管。服务端的 gRPC 处理、私有模型加载、前端及真实会议数据不在此仓。

## 1. 开始验证

在仓库根目录使用 Python 3.10+。已有生产 NeMo 环境只需要安装基础依赖。模型包按需安装，不在生产环境中升级共享依赖。

```bash
python -m pip install -e ".[test]"
python -m pytest -q
python -m experiments.win24 --demo --out win24_out_demo
```

HF 后端另用项目的 models 可选依赖。全部模型使用本地路径。demo 使用构造的 12 行和人工变化的帧分数，目的是观察同一条短插话在四档的冻结结果。observe 与 append 必须完全一致。合成分数没有会议精度含义。

## 2. 接入流程

一个会话一个串行写入者，共享只读模型权重。音频为 16 kHz float32 单声道，范围 [-1,1]，采样点从 0 连续计数。ASR 轮次为递增整数。时间统一为从本会话原点起算的毫秒。词使用原始、单流、单调且无交叉的真实时间。仅有句时间时每句作为一个 Word。重叠行请留在上游原账本单独打分，不可静默删行。下游可以收到多段结果，沿用原有投影和协议。

每次处理返回的事件按顺序送原发布器。文本由 ASR 在首发时独立送出，宿主收到非空 final 时立即提交。系统从调用 submit 的单调时刻开始计时，若上游排队较久须把排队计入单独的端到端延时。Word.change 仅表示此词之前换人。空轮、最近一轮完全相同的重发不占窗口，更早的乱序重传应在宿主去重。

- 收到第六个非空 final 时，先封存第一轮，再使用新轮文本和 CHG。达到 10 秒时保留最后已发布版本，取消后续改动。两者先到者生效。age_ms 设置成 null 可对比纯五轮。会话静默时也要由同一个串行调度器在 session.deadline 到点调用 tick()，建议每 50～100 ms 轮询。库内没有独立定时线程。
- 事件 round_id、revision、final 和 segments 沿用原仓。final=True 是行的冻结快照。若标签未改变，不要为状态变化重复发送标签包。转发时按会话、sid、sn 去重，旧链路仍需 LabelLedger 处理 rl=0 和 PIN。UNKNOWN 及 ~ 开头的候选不是正式全局身份，交给原有临时显示适配器。客户端如果只允许五个 sn，还需与五轮取交集。会尾全局改判仅进定稿账本。
- 读写原 Session 的冻结库、独立声纹参考、槽历史、联合解码；历史补丁不触发新声纹或二次判同。普通新语音首次取样和候选晋升仍走原预算。要求 rounds=5、extra_embeddings=0。overlay_ms 限制接受修订的回溯距离，已接纳结果保留至基础环覆写。
- 原始音频环复用 Config.buffer_s。默认 120 秒可支持 90 秒重放。可设 300 秒以对比 60／90／120 秒。环满只覆写 PCM，不重置主流。按 float32 计算，300 秒 PCM 每会话约 18.3 MiB，另有概率、声纹片段和运行状态。

### 2.1 HF 原生流入口

```python
from dataclasses import replace
from streamid import Config, Nemotron, ResNet34LM, LiveOptions, RealtimeMeeting, Word

base = replace(Config.load("speaker_rec.yaml"), buffer_s=300)
opt = LiveOptions.load("live_win24.yaml")  # 首轮 observe
diar = Nemotron.load("/models/Nemotron-3-Diarization", device="cuda")
encode = ResNet34LM.load("/models/voxceleb_resnet34_LM.pt", device="cuda")
m = RealtimeMeeting(diar, encode, options=opt, config=base)
# 各回调按真实到达顺序执行。publish 是宿主已有的输出处理器。
publish(m.audio(start_sample, pcm))
publish(m.asr(round_id, [Word(text, start_ms, end_ms, change)]))
publish(m.tick())
publish(m.end_audio())  # 冲刷模型后仍可提交迟到的 ASR final
publish(m.finish())     # ASR final 已收齐后执行一次
```

普通 state_dict 请传入现有的 factory、fbank，或直接把已有 encode(pcm) 注入。HF 适配以项目锁定的 Transformers 5.27.1 为基准，使用流私有的 SpeakerCache.update，在缓存移出之前提取本次前向中 FIFO 部分 logits，逐槽 sigmoid。保持原始模型返回和缓存推进。连续输入下，旧 FIFO 对应当前新帧起点之前的连续真实帧。此接口不适用于拼接中间跳时、动态 VAD 裁剪后未还原的音频。未支持的后端请求 observe/apply 会显式失败。

### 2.2 本地 NeMo 服务入口

如果已有分轨线程自己驱动 NeMo，请不要再创建一条 HF 主流。使用 streamid/nemo.py 中的 forward_with_fifo 替换原来的一次 forward_streaming_step 调用。目标版本为 [NeMo Speech v3.1.0](https://github.com/NVIDIA-NeMo/Speech/blob/v3.1.0/nemo/collections/asr/models/sortformer_diar_models.py#L1395-L1553) 的 eager eval 高分辨率路径，不支持编译包装、训练、return_logits 或 update_state=False。原包和模型不需要全局打补丁。若服务已经直接修改了 NeMo 源码，也可用低层 nemo_fifo 与 Step。

```python
from streamid import RealtimeSession, LiveOptions
from streamid.nemo import StreamRow, forward_with_fifo

s = RealtimeSession(encode, compare=compare_speaker, config=base,
                    options=LiveOptions(history="observe"))
# 音频接收线程向单写入者投递。此处只追加原始音频。
s.push_audio(pcm, start_sample)
# 以下为单流示例，批量时 rows 与当步实际 batch 顺序一致。
# epoch、seq、start 必须由提交端在发起推理时绑定，异步返回后不能重取。
meta = StreamRow(epoch, seq, start_frame, valid_new_frames)
result, steps, warnings = forward_with_fifo(
    model, [meta], streaming_state=state, total_preds=total_preds,
    processed_signal=processed_signal, processed_signal_length=lengths,
    left_offset=left_offset, right_offset=right_offset,
    drop_extra_pre_encoded=drop_extra_pre_encoded,
)
state, total_preds = result
publish(s.step(steps[0]))
publish(s.submit(round_id, words))
publish(s.tick())
# 上游模型已冲刷最后有效帧且已经 s.step 之后
s.seal_activity()
publish(s.refresh())
# 这里仍可提交迟到的 final
publish(s.finish())
```

- 上例变量由现有服务提供。模型在原有 inference_mode 中仅执行一次原始 step。新张量以 10 ms 为单位。total_preds 如只需要增量，可每步输入兼容 dtype 和形状的空历史 [B,0,8]，避免整会历史增长。原代码依赖累计输出时先保留其原逻辑。普通 9 步块最多为 72 个 10 ms 新帧，尾块和异步混批必须传实际有效帧数，不能把右看或 padding 算进去。
- 适配器在该次调用中用局部代理取出 forward_infer 的原始概率，读取更新前的有效缓存长度，处理同步逆排列，按行与官方返回的新区逐值核对。核对不通过丢弃该行历史并返回 warnings，保留新帧。调用端必须记录 warnings，按会议和 step 关联。不要在已推进状态上重试同一步。测试过模拟同步排列、混批有效长度，尚需真实安装版本和权重验收。
- StreamRow.origins 缺省只适用于连续真实音频。存在跳时或前缀时必须传更新前该流 FIFO 各 10 ms 子帧的绝对编号，合成音频和无效帧填 -1。跳变处会拆成独立 Patch。实时帧时间不可重置，不得按 AOSC 压缩位置反推时间。新帧严格连续，迟到历史可以单独调用 s.patch_activity(epoch, seq, patch)。旧 epoch 直接丢弃。未接入历史时，使用 LiveOptions(history="disabled") 和 Step(epoch,seq,start,new)。
- 生产流的 update_period 在创建底层模型时显式设置，LiveOptions.update_period 只作用于 HF。分别测试默认 222 和实验 128，同一档必须各采一次新流。切勿用离线整会 pcache 截前缀代替。
- NeMo 适配层只驱动已有分轨线程。可选影子控制器还需要能独立接收 PCM 并维护缓存的后端实例。参考仓自带 HF PCM 入口，私有 NeMo 服务须提供同契约的独立后端工厂。

## 3. 历史人声前缀和重建

首轮只做影子验证。HF 示例中的 pool 请由宿主按卡共享，在服务退出时关闭，不在实时回调中创建和等待线程池。不能复用 A 的缓存。

```python
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import yaml
from streamid import Shadow, Rebuild

pool = ThreadPoolExecutor(max_workers=1)
settings = Rebuild(**yaml.safe_load(Path("live_win24.yaml").read_text())["rebuild"])
shadow = Shadow(lambda: Nemotron(diar.model, diar.p), pool, settings)
# 创建全新会话和全新 diar 后，把 shadow 交给 RealtimeMeeting
m = RealtimeMeeting(diar, encode, config=base, options=opt, shadow=shadow)
# 在五分钟回放第 180 秒投递一次，仅在 takeover=False 时允许
started = shadow.start(m.session, force_test=True)
# 继续处理音频和 m.tick()，检查 shadow.last_result 和 shadow.stats
```

1. 先跑不重建，再保持时点一致，用 anchors=0、2、4 对照。重放默认 90 秒。前缀每人从已冻结、另有独立样本支持的真实语音中取 2～3 秒，尾随 320 ms 静音。最多四人，优先补充重放区缺少的身份，允许选不到。不会把前四个输出列直接绑给锚点。重放不写入真实 ASR、全局库或计分时间轴。
2. B 按一秒输入批次可取消地预热，随后追赶新增样本。服务将 GPU 压力通知给 m.session.set_pressure(True)。发生积压、超时、关闭或证据不够时保持 A。宿主应在空闲时继续 tick 以便完成追赶。线程池只限制并发，无法抢占已经提交的 GPU 内核。
3. 前段用可信样例做一对一槽映射，分数主要为归一化活动重叠，前缀只提供有限加分。最后 15 秒留作检查。至少两人、四秒有效持出证据，B 相对 A 的支持时长比例提升至少 5 个百分点且任何已覆盖人不退化才通过。参考样例来自当前会内库，属于代理指标，不能替代真实 GT。
4. automatic=true 目前只检测同一槽近期多次命中其他可信身份并有新冲突的情况。默认关闭。takeover=true 另外独立控制实际切换，先在隔离回放中启用。切换点为 A 的提交水位，B 只追加超出部分。出于保守考虑，未出窗的旧代行保留最后展示结果，跨切点迟到的行标未决，不借用新代槽号。全局库与历史字幕保留。使用真实客户端前先验证跨代行为。
5. 本版本没有实现自动永久合库、所有异常类型检测、跨会话声纹共享及生产 GPU 抢占调度。长会的连续准确率与额外负载需要独立压测。

## 4. 本地配对实验

```bash
python -m experiments.win24 --manifest data/manifest.jsonl --resnet /models/voxceleb_resnet34_LM.pt --device cuda --config speaker_rec.yaml --out win24_out_full
```

这个入口接受已经完成的**流式逐步证据**，每次重放仍调用声纹模型并重新演化库。命令行内置 TorchScript 加载器。私有 state_dict 或 compare_speaker 服务请从本地适配 replay 函数的回调。不要把旧 Win23 的冻结快照喂给此脚本。每次指定新输出目录。每行清单路径相对于清单文件。

```json
{"id":"M001","wav":"M001.wav","events":"M001.events.jsonl","reference":"M001.ref.json","enroll":{"A":"regA.wav","B":"regB.wav"}}
```

音频为单声道 16 kHz PCM16 WAV。enroll 为可选的开会前已知参考。reference 独立存储每个非空 round_id 到固定全局 ID 的 JSON 映射，如 {"1":"A","2":"B"}。匿名无注册会议先在评分端确定固定映射，不得用真值在模型端实时匹配。GT 仅供事后算分。多段轮次按时长最多的标签投影，同分取最早。若本地一个轮次包含多个 sn，请另用现有逐行账本按 sn 评分，不能混报两个分母。

事件 JSONL 依照真实可用时间排序。at_ms 采用同一单调时钟。示例为结构说明，step 的 new 和 probs 实际需填写完整二维数组，建议在调试录制端直接使用 experiments.win24.step_record(step, at_ms)。大数组应异步落盘，避免影响主线程。

```text
audio     at_ms, end_sample（实际输入绝对末端）
step      at_ms, epoch, seq, start, new[T,8], patches[{start,probs[T,8],valid}]
asr       at_ms, round_id, words[{text,start_ms,end_ms,change}]
pressure  at_ms, busy（可选）
seal      at_ms（模型尾帧提交完成）
finish    at_ms（最后一个 ASR final 已收到）
```

逐行对象用 kind 标明事件名。必须包含全部音频水位与空的 patches 列表，不能把未落盘的历史帧当作无变化。脚本只重放单代主流，跨代影子实验请用真实 PCM 实时入口执行。虚拟时钟会在相邻事件之间处理到期定时器。输出 summary.json 和每会各档的冻结账本、计数器。append、observe、fifo、stable 共享相同输入事件，分别隔离采集、修订、连续确认的影响。基线为同一 Win24 五轮规则下仅新增帧，不能直接当作旧线上 86.62%。需另跑原业务 A/A、真实客户端收包和多租户 GPU 延迟。

提交验收时请重点记录 patch_frames、changed_frames、slot_flips、crop_skipped、held、freeze_age、freeze_rounds、freeze_eos、invalid_patch、primary、checks、每百行改号和身份库规模。patch_frames 是逐步看到的帧次，同一帧可以出现多次。固定分母下 delta_pp 应等于 100 × (fix−brk) / N。显示版本、客户端 ACK、原 wire 和时钟由宿主落盘。任何未到达的 ASR、尾段重推证据或 GT 都不能回灌实时分支。
