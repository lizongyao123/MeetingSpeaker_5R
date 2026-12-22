# win20 流式归因与离线纪要实验

## 建议接入顺序

保留原权重、五轮非空 ASR 修订窗口和已冻结字幕。先用四轨 win19 配置录制一次基线，再对相同到达序列离线打开 weak_recall。最后单独检查块级建议。四轨 win20 配置只改一个判决开关，通用八轨配置默认开启。需要回退时设 weak_recall 为 false。上游水位线、GPU 积压保护与 PIN 接入沿用 [win19 说明](Win19_ZH.md)。

### 1. 弱声纹命中

原边界补判遇到任何检索命中就退出。现在有检索结果且全部未通过判同、没有明确复核结论时，允许从邻段补充候选。要求帧支持至少 0.60、邻段直接声纹通过、可信得分至少 0.60、竞争分差足够、没有跨越对应的显式换人，且没有槽位冲突。拒绝临时候选编号。原有强命中、明确判异和冲突保护保留。补入的标签只参与解码，不作为新声纹锚点。未打开额外 GPU 推理。审计字段 vp_state、weak_recall、retrieval、boundary_ids 和 evidence 可用于统计实际生效率。

### 2. 记录和重跑

从仓库根目录执行。插件由部署方提供，build(args) 返回已有 diarizer、encode、可选 compare 和 enroll。4 轨必须输出按原始时间顺序追加的 10ms 帧概率。测试资料由部署方本地保存。

```bash
python -m streamid.replay meeting.wav asr.jsonl --plugin your_backend \
  --config speaker_rec_win19_4slot.yaml --state meeting.state.jsonl > baseline.jsonl
python -m streamid.state_replay meeting.state.jsonl
python -m streamid.state_replay meeting.state.jsonl --weak-recall on \
  --blocks --minutes minutes_labels.json --reference fixed_ref.json > result.json
```

程序先用原参数逐次验证输出事件、声纹库版本和冻结证据。通过后再重跑对照策略。无参考答案时省略 --reference。--minutes 只创建独立的身份标签文件，保留 round_id、first、stop 和媒体时间，可关联原文。命令行不写回在线字幕、历史库或客户端。--blocks 单独使用时只输出建议。

实时接入可在预注册完成、第一块音频到达前包装 Session。所有后续输入都走同一个记录器。sink 必须按序持久化每个字典，建议离线录制或通过专用写线程异步消费，不要阻塞在线 GPU 工作线程。

```python
from streamid.state_replay import Recorder
recorded = Recorder(session, sink)
recorded.push_audio(pcm, start_sample=0)
recorded.push_activity(probs, start_frame=0, stable_until_ms=stable_ms)
events = recorded.submit(round_id, words)
# 后续继续通过 recorded 提交音频、分轨、刷新和压力变化。
# 上游冲刷完毕、ASR 已结束后执行
recorded.seal_activity()
events += recorded.finish()
```

L2 文件含声纹向量、注册编号、分轨概率、时间及复核结果，属于敏感数据。默认关闭。CLI 以独占方式创建，POSIX 权限 0600。不得提交版本库。未保存原始 PCM 和 ASR 原文。录制包含 CPU 序列化与存储开销。仅支持 extra_embeddings=0，初始状态只允许预注册。录制期间不要从外部更新声纹库、多尺度后台发布或调用历史提纯。外部变更会中断验证。缺失向量或判同、丢包、重复事件、时间单元变化、缺少 finish 皆应视为不可比较。L2 可重跑决策和内部库状态，不能模拟原始 GPU 争用、生成新声纹、恢复旧 L1 未记录的证据，或推断不同版本 ASR 的分句对齐。

### 3. 参考与指标

fixed_ref.json 为完整原子词段数组。以 round_id、first、stop 唯一配对，first 从 0 起，stop 不包含在内。必须事先把真值映射至同一套固定的会议身份字符串。不要给每个实验重算最优排列。GT 仅在方案运行后用于评分。

```json
[{"round_id":1,"first":0,"stop":3,"speaker":"G0001"}]
```

- units 是冻结原子词段数，不等同于客户端合并后的行数。changes 仅列冻结差异。online_delta 是原始录制冻结结果到本次重跑冻结结果的 fix、brk、net 和百分点变化。minutes_delta 单独衡量本次冻结结果到影子纪要。
- metrics 各项为计数。gallery 是决策时库内存在正确 ID 的数量。queried 表示有主查询。top1、top3 按检索截断前的综合声纹分统计。candidate 检查解码前的显式候选编号，provisional 记录候选中出现临时编号的数量。新人的临时编号尚未转为正式编号，此时不能把显式召回率当作新人可识别性。correct 和 unknown 按冻结标签计。
- error_stage 按优先顺序输出证据未就绪、存在候选但最终未选中、库中无该 ID、前三被过滤、无查询样本、未进前三。属于排查线索。不同分句的 run 应另外对齐固定参考单元。
- @review 编号是待确认拆分。不会用 GT 自动命名或自动获得正确分数。需另做独立人工验证。单次回放的结果不能证明实况提升。

### 4. 影子纪要的三个动作

1. MERGE 使用两库各至少两块、三段独立证据和 5 秒干净语音。要求共享同一代槽位，双向相似度均达到 0.65。独立同时活动、两个已注册身份、只靠传递相似均不合并。输出可撤销的别名表。
2. REASSIGN 以同槽连续发言为块，显式切换、声学换人、重叠、重置、较长停顿和强声纹冲突会断开。要求至少五轮、三个独立样本和 4 秒有效语音。从所有参考库排除当前整块，用其他发言的第二高样本相似度作为支持，要求目标分不低于 0.65、优势至少 0.08、支持率至少 75%。不使用改判后的结果继续自证。
3. SPLIT 只在原库有独立参考、查询块内部一致、所有库均不支持且没有预注册和缺证竞争库时生成待审核编号。所有动作均保留原始冻结标签。规则为实验起点，详见 streamid/blocks.py 中的 Rules。

## 本地检查

```bash
python -m pytest -q
python -m experiments.win20_smoke
```

合成回放以振幅模拟身份，验证 900 轮、四槽、五轮冻结、状态重放和额外调用预算。真实数据仍须检查首显和冻结覆盖率、固定参考配对净收益、长错带、平均人数及吞吐。
