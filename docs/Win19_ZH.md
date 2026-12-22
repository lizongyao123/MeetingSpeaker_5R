# win19 流式归因接入与验证

本版修改 MeetingSpeaker_5R 参考引擎。生产端的 ASR 透传、GPU 队列、PIN 客户端和 AliMeeting 录音需要在原服务内联合验证。保留现有模型、五轮非空 ASR 窗口、轮级递增版本与显式替换事件。WAIT 不占轮次。终态生成后不回写。单轮可以有多段，按 first 与 stop 保持词序。

## 1. 接入原始分轨概率

外部分轨每 10ms 输出一帧独立活动概率，保持原 PCM 时间轴，按序追加。不要先取 argmax、归一化成单人分布或把区间重新填成 0/1。槽位数固定为 4 或 8，切换模型时使用匹配的配置。8 轨默认配置适配已稳定输出，附加等待为零。4 轨影子配置在没有显式水位线时给普通、切换、短于一秒的段分别预留 320、800、1000ms，取最大值。两种方式都要求帧覆盖完整。该分支不接受重叠追加的滑窗，需上游先处理重复帧。

```python
from streamid import Config, Session, Word

cfg = Config.load("speaker_rec_win19_4slot.yaml")
s = Session(encode, compare=compare_speaker, config=cfg, audit=audit_sink)
s.push_audio(pcm16k_float, start_sample=0)
s.push_activity(probs, start_frame=0, stable_until_ms=stable_ms)
events = s.submit(1, [Word("嗯", 100, 340, change=True)])
# 当稳定进度更新但没有新增帧时，使用以下调用并消费返回的修订。
events += s.advance_watermark(later_stable_ms)
```

每场会议单线程串行调用。上例中的水位线单调递增，不能超过已收到的活动帧末尾。显式水位线已经包含右上下文保护，后续每批都要传，服务不会再次追加等待。尚未稳定的帧只允许延迟确认，不能原位替换。没有外部水位线时省略 stable_until_ms，依赖配置等待。在每批新帧后调用 refresh() 并消费修订。上游真正 flush 完成时调用 seal_activity()，之后可继续提交迟到的 ASR。最后 finish()。若显式水位线未确认最后一段且未 seal，finish 不会把未确认的帧当成稳定帧。

只有句窗时每句提交一个 Word，change 标记在切换后的首个词上。透传字词时间时使用真实词起止，词间空隙不计入概率积分。不要根据文本字数虚构时间。无词时间时无法拆开同一行内的两人文本。

## 2. 输出与门限

保留 status 与 final，新增 decision_state。pending 表示帧未到齐或资源限流，展示 UNKNOWN。provisional 表示证据未决或临时簇。confirmed 仍允许五轮内修订。frozen 后固定。第六轮加入前冻结最老一轮，证据仍缺失时冻结为 UNKNOWN，禁止回填前人。已有 LabelLedger 继续用于旧的单人行协议，接入边界见 [PIN 说明](Streaming_Evidence_ZH.md)。不向生产客户端自动发包。

多窗口保留完整句、左右单裁、双裁和中心区。短于 300ms 不裁。仅在内部等待和左右帧均足够时加左右平移探针。每帧按实际覆盖毫秒计权，主槽由完整窗与稳健汇总联合选择。重叠检测和可用单人区间仍使用原始独立帧。背景静音不得单靠邻句补身份。

两秒内且无明确声纹候选的边界段可以借用相邻干净声纹支持的槽位，进入原有五轮 Viterbi。若 ASR 已标切换、短段候选得到后一段支持，后一段只有声学切换时对同一身份免重复转移惩罚。显式连续两次 ASR 切换仍独立处理。借用的身份不写库。该机制只调整已有词段的归属，不修改文本、时间戳或已冻结的历史。

## 3. GPU 预算与后台维护

- extra_embeddings 默认 0，关闭半段稳定性和未来补充声纹。每个新非空 ASR 提交重置辅助预算，refresh 和 WAIT 不重置。主查询、预注册和原有 compare_speaker 仍可能调用模型。max_checks 控制复核次数，0 会阻止需要二次确认的候选晋升。不要把零额外推理理解为零总推理。
- backlog_ms 按已收 PCM 减稳定帧进度计算。超过 max_backlog_ms 或宿主调用 set_pressure(True) 后暂停新主查询、辅助查询、判同、新建库及冻结写入。已有缓存仍可用于判决。恢复时 set_pressure(False) 后 refresh()。new_ids_per_minute 约束媒体时间滚动一分钟内分配的数量，默认 12，不限制会议总人数。该值和积压线须按线上形态校准。压力信号由宿主提供，引擎不自动探测 GPU 利用率。
- 缺少半段校验的单个长样本先建立 tentative 档案，可显示稳定编号，但复现要求更严格，不更新槽位先验。后续独立样本通过写入条件后转正。关闭半段校验会削弱对单槽内部隐藏混音的识别，须检查冷启动误建库率。
- 在线重建先以独立片段已有向量作为临时评分库。多尺度拼接重编码延后执行。宿主可使用下列方式接入隔离的后台执行器，限制每个会话最多一个在途任务。只有在没有压力、任务空闲时取最新快照。引擎不会自行创建 GPU 线程。

```python
# 以下操作在会话 actor 执行，worker_encoder 使用独立推理资源。
from streamid.bank import Bank
job = None if s.overloaded else s.bank.maintenance_job()
if job is not None:
    future = executor.submit(Bank.compute_scales, job, worker_encoder, s.c)

# 后续事件中，确认 future.done() 且会话仍在运行，再在原 actor 上执行。
# 需要保留原 job 对象，发布时旧快照会被拒绝。
if job is not None and future.done() and not s.closed and not s.overloaded:
    applied = s.bank.publish_scales(job, future.result())
```

未接后台时使用已有片段向量，和上一版完整多尺度的评分分布可能不同。不要在实时线程调用历史 purify 或非延迟 Bank.rebuild。audit 中 calls 为累计调用数，primary、extra、checks 分开记录，overload_freezes 按受影响词段计数。比较时同时核对宿主 GPU 排队、分轨 RTF、积压 P95、UNKNOWN、预测人数及库更新次数。

## 4. 回放与消融

```bash
python -m pytest -q
python -m experiments.win19_smoke
python -m experiments.win19_smoke --rounds 18 --trace demo_trace.jsonl
python -m streamid.decision_trace demo_trace.jsonl
python -m streamid.decision_trace demo_trace.jsonl --no-boundary
python -m streamid.decision_trace demo_trace.jsonl --transition-scale 0.5
```

真实媒体回放使用原有 streamid.replay 命令，追加 --trace trace.jsonl 和 --audit audit.jsonl，两个路径需不同。trace 可选，包含原始概率、词时间、局部槽位、候选及解码前后状态，未保存声纹和 PCM。审计日志含文本。线上使用非阻塞事件队列，避免大量同步 JSON 写盘。发生丢包时废弃不完整的回放。

L1 回放固定当时的候选、槽位和历史状态，仅重算解码器，可移除边界附加候选和重复切换豁免。changed 统计每次解码中不同的词段，同一轮可能多次出现。无改动回放应为零。该值不等于净改对数，不模拟新身份反馈、重建或 GPU 争用。逐条差异通过 replay_decisions(records, no_boundary=True) 读取。真实精度需使用冻结行和客户端快照按固定参考单位配对评分。

在同一组会议逐步启用水位线、multi_window 和 joint_boundaries。与 win18 对照时保持同一原文、到达顺序、ID 映射和未决计分。按会议统计 fix、brk、UNKNOWN、短句、重叠和长错带。严禁使用第六轮文本修订第一轮。若调整后续写库逻辑，使用独立的全链路回放。
