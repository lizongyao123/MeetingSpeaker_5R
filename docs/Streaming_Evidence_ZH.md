# 五轮流式归因升级

> 此页记录早期分支。当前默认预算、水位线、候选身份与声纹重建行为以 [win19 说明](Win19_ZH.md) 为准。

本页描述当前实现。保留 Nemotron-3、ResNet34-LM、外部 compare_speaker 及原模型加载接口。每场会议仍由一个串行 worker 持有 Session。所有时间使用原始 PCM 时间轴。仅最近五轮非空 ASR 可变，WAIT 不占轮次。第六轮文本加入前先冻结最老一轮。未引入模型训练、外部服务或新的运行时依赖。

## 证据和更新路径

1. decoder.boundaries 在原有稳定活动段上补充短词边界。相邻词均至少 80ms、各自平均主槽概率达到 0.8、次槽不高于 other 时，可以识别短于 min_switch_ms 的切换。ASR 切换始终保留为分段点，身份由后续解码决定。
2. context.word_stats 按词与每个 10ms 帧实际交集计算主槽均值和主次槽差，词间空隙不计入。默认主次差低于 0.20 时保留 UNKNOWN。完全重叠保持未知。部分重叠仅在单人占比至少 70%、独占片段达到 min_write_ms、声纹得分至少 0.70 且通过原有判同及候选间隔检查时给出身份，仍标为 overlap，禁止写库。
3. Session._context 在每次刷新时重新检查不到 1s 的短段。等待后续转录覆盖 760ms，只使用同槽、连续、独占、无切换的音频，最多 1520ms。主判没有声纹候选时才使用扩展片段查询。该片段不能新建身份、晋升或更新库。不会为了等未来音频而阻塞首次返回。future_ms 设为 0 可关闭扩展。这里按短段触发，未逐帧运行第二套编码器。
4. 超过或等于 stability_ms 的单人样本再编码前后两个不重叠半段。余弦低于 stability_cos 的片段被隔离，不能提供身份或充当后续锚点。每个新长样本增加两次短推理，缓存上限 160 条。历史 purify 也执行此检查。对已导入的同时间片段，查询排除相交样本并放弃含其内容的混合尺度，只用独立来源。建议先以 apply=False 审查历史修复报告，再决定是否应用。
5. SlotHistory 仅记录冻结且有直接声纹支持的高置信标签。单次支持保留 slot_prior_ms，重复一致支持延长至 history_ms，默认 90 秒，每槽最多 64 条记录。其余会内身份由原声纹库维护。高置信同时激活持续至少 min_switch_ms 的两个槽若绑定同一身份，禁用对应历史先验。这个约束只影响历史推断。接口接收单路非重叠 ASR 词，不做多声道联合分配。模型重建时在新活动帧到达前调用 session.reset_slots()，保留媒体时钟和全局身份。
6. 审计回调保留每次刷新时的候选分、实际入选排名、前两名分差、fmargin、独占比例、片段稳定性、隔离原因、补充声纹长度、槽位先验来源和时间差、解码势能及写库前后版本。rank 指当前标签在本次声纹候选中的位置，非真值排名。分数不是校准概率。日志包含转录内容，按会议数据权限保存。

## 旧客户端兼容

原生事件仍以 round_id 和 revision 整轮替换 segments，按最高版本消费，final 后冻结。多说话人的一轮不得压成一个 sn。仅在上游已经提供稳定的单人行编号和正整数 ID 时使用 LabelLedger。显式的 speaker=0、未知身份和候选字符串不能直接传给 rl。每条流独立实例，按上屏原顺序追加，迟到的修订在对应原行到达后应用。

```python
from streamid import LabelLedger

ledger = LabelLedger()
ledger.append(136, 4)
ledger.append(137, 0)
ledger.append(139, 0)
packet = ledger.revise([(136, 5, 1)])  # sn, speaker, version
assert [(x["sn"], x["kind"], x["speaker"]) for x in packet["updates"]] == [
    (136, "rev", 5), (137, "pin", 4)
]
assert [r["speaker"] for r in ledger.snapshot()["rows"]] == [5, 4, 4]
```

append 可能返回补丁，尤其是前一行已改判、新继承行才到达时。revise 每批每行只给一个生效版本。两种调用返回 None 时无标签包。否则由宿主按 sequence 依次原子提交，pin 只明确原行身份，不计入模型改判，不增加转录行。pin 版本可为 0，不能占用真正修订的版本。丢包或重连时从 snapshot 恢复全部显式行。该账本按会议线性存储行元数据，不保存声音。宿主负责轮次冻结、ID 映射、传输与会话结束后的释放。未验证客户端支持时先影子回放，禁止把标签包作为新增字幕发出。

## 上线前验证

```bash
python -m pytest -q
python -m examples.demo
python -m streamid.evaluate demo_out/reference.json demo_out/events.jsonl
python -m streamid.replay meeting.wav asr.jsonl --nemotron /models/nemotron --resnet /models/resnet.pt --audit audit.jsonl > events.jsonl
```

最后一行需要本地 Nemotron 目录与 TorchScript 声纹权重。使用私有模型时通过 --plugin 指定提供 build(args) 的模块。对照基线固定同一批 PCM、词序列、到达顺序、参考映射和未决计分方式。分别报告首显、第五轮冻结、客户端重载和纪要导出。比较固定词级准确率、覆盖率、改对与改坏、声纹误入库率和推理耗时 P95。逐项复核开场剪辑、极短插话、同槽换人、重叠和长时间回归。默认参数均待目标域标定。90 秒仅维护有界槽位历史，不执行全量音频重聚类。

设计参考 [eDIAR](https://github.com/KyuDan1/eDIAR)、[FASTDIAR](https://github.com/microsoft/fastdiar)、[Diart](https://github.com/juanmc2005/diart) 和 [WhisperLiveKit](https://github.com/QuentinFuxa/WhisperLiveKit)。本实现沿用仓库的身份判定和五轮协议，未引入上述项目的模型文件。
