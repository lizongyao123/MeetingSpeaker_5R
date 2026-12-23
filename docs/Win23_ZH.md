# Win23 本地验证指南

本轮先回答两个问题。固定刷新间隔后，W300 相比 W120 还能减少多少误改？对同一批模型提议使用最后一次、加权投票或一致性确认，能否减少早期高分误判锁定？默认只改会议记录草稿，沿用原五轮字幕和线上声纹库。Win22 原配置保持可用。

## 1. 无权重冒烟

在仓库根目录运行，使用 Python 3.10 或更高版本。每次指定一个未创建的输出目录。

```bash
python -m pip install -e ".[rolling,test]"
python -m experiments.win23 --demo --out win23_out_demo
python -m experiments.win23 --from-traces win23_out_demo --out win23_out_cpu
python -m pytest -q
```

合成会议有 150 行。三种固定窗和一个自适应窗，每种窗用五种决策方式及三档分差，共 60 组读数。两个输出目录的 summary.json 应完全相同。声源由振幅模拟，不代表 AliMeeting 精度。

## 2. 用已有 win21 三路插件回放

如果已有 aud/<会议ID>.wav、rows/<会议ID>.jsonl 和 ref/<会议ID>.json 三个子目录，可自动生成清单。将 data_root 换成实际根目录，可追加 `--group mid48 mid48_keys.json`，分组文件为会议 ID 的 JSON 字符串数组。以 rows 目录为准，检查输出场数和数据集预期相同。

```bash
python -m experiments.win23_manifest data_root --out manifest.jsonl
```

也可手动准备 UTF-8 的 manifest.jsonl，每行一场。路径相对清单所在目录，id 可用字母、数字、下划线和连字符。groups 可省略，仅做分组汇总，可以重叠。请按实际会议名单给出。

```json
{"id":"M001","wav":"aud/M001.wav","rows":"rows/M001.jsonl","reference":"ref/M001.json","groups":["mid48","ge4"]}
{"id":"M002","wav":"aud/M002.wav","rows":"rows/M002.jsonl","reference":"ref/M002.json","groups":["lt4"]}
```

WAV 要求单声道 PCM16、16 kHz。rows 文件格式沿用 [win22](Win22_ZH.md)，每行一个已解析线上编号的唯一 sn，按标签实际可用时间排序。保留原始重叠行，不传入 rl=0 继承标记或会尾修改后的结果。每场使用一个固定映射的参考 JSON 对象，例如 `{"136":"5","137":"4"}`。没有真值时全批省略 reference，仍可核验改判频次和成本。

```json
{"sn":136,"start_ms":1000,"end_ms":2100,"arrival_ms":3300,"speaker":"4"}
{"sn":137,"start_ms":2050,"end_ms":3100,"arrival_ms":4500,"speaker":"4"}
```

先运行一小批，确认插件与输入匹配。确保本地 plugin_flex21 模块可导入，导出 build_reviewer(args)，返回接受 Window 的可调用对象。模块及模型权重由部署侧提供。每场每个窗口档创建独立 reviewer，建议插件缓存只读模型权重、重新初始化会话状态。args.profile 是实际生效的 WindowConfig。插件只能用 job.audio、job.rows 和当前时刻已到达的历史数据，不可从路径读取整会音频参与判决。示例调用不启动 gRPC，不需要更改评测服务器。

```bash
python -m experiments.win23 --manifest manifest.jsonl --plugin plugin_flex21 --windows 120 300 --hop-s 15 --policies max latest vote agree --margins 0 0.2 0.5 --out win23_out_pilot
```

正式比较时加入 W60 和 auto，保持相同的步长、预热、右上下文和判决后端。若没有插件，可将 --plugin plugin_flex21 换成 --nemotron /models/Nemotron-3-Diarization，使用原生单路及其独立的槽位映射规则。两种后端应分开报数。

```bash
python -m experiments.win23 --manifest manifest.jsonl --plugin plugin_flex21 --windows 60 120 300 auto --hop-s 15 --warmup-s 60 --right-context-s 5 --out win23_out_full
python -m experiments.win23 --from-traces win23_out_full --policies max latest vote agree voice --margins 0 0.1 0.2 0.3 0.5 --out win23_out_scan
```

每个窗口长度的模型推理只做一轮。后续策略及门限复用同一批提议。CPU 回放需要新日志，旧版仅有 updates 的记录无法还原被拒提议。不同窗口、步长、右上下文或模型需要重新采集。原始插件内部已过滤的候选不可恢复。要复现旧 P1，先核对实际使用的 YAML、步长、丢弃行及分母，不能直接对比历史汇总数。

## 3. 配置与策略

[rolling_win23.yaml](../rolling_win23.yaml) 给出 W300、预热 60 秒、步长 15 秒和右上下文 5 秒。min_confidence=0.25、min_margin=0 用于采集，publish_margin=0.2 用于主日志的改判。扫描时仅替换 publish_margin，实际分差下限取两者最大值。插件若内部写死了阈值，需要先确认输出确实覆盖目标范围。内置单路在映射前还有独立过滤。

| 策略 | 规则 |
|---|---|
| max | 沿用历史最高分差，同分不更新，包含支持原标签的提议 |
| latest | 最近一次通过门限的提议 |
| vote | 最近三次有效提议中至少两次支持最新候选，且其 confidence × (1 + margin) 权重占比超过一半 |
| agree | 最近三次有效提议全部指向同一身份 |
| voice | vote 加独立声纹保护，缺少双边分数时退回 vote |

多窗策略要求相邻有效提议至少新增 min_new_s 秒音频。间隔超过两个步长重置投票历史。相邻窗口仍共享音频，票数不能解释为独立概率。若插件仅输出与线上标签不同的项，则一致性仅针对已返回的改判提议。建议同时输出支持原编号的候选，以便纠正早前的误改。

自适应档 auto 保留 300 秒环形缓存，默认用 120 秒。最近 120 秒至少四个已确认线上编号，或最近五条至少两条缺少有效锚点时，用 300 秒并保持 60 秒。只用已到达的原始线上行，GT 和改判结果不进入选择逻辑。此规则是待验证假设，尤其需要观察碎库造成的误触发。

## 4. 独立声纹保护

默认不增加同步 embedding 调用。若本地插件已有干净声纹缓存，可在返回 Proposal 时传入两个原始余弦值。下面的 block 是整段待判语音的绝对毫秒范围，必须覆盖待判句。refs 由多条 (全局编号, 开始毫秒, 结束毫秒, 证据可用毫秒, 256维向量) 构成。请仅传独立可信片段，不能用本次重判后的标签回填。

```python
from streamid.fusion import independent_cosines
from streamid.rolling import Proposal

a, b = independent_cosines(query, block, refs, row.speaker, target, job.end_ms)
p = Proposal(row.key, target, confidence, margin, original_cos=a, target_cos=b)
```

排除和当前块相交的片段以及迟到参考，对每个编号要求两条互不重叠的片段，以较低的一条作为支持。默认原身份得分至少 0.60 且比目标高至少 0.15 才否决。检查 voice_pairs 和 reason_voice_veto。voice_pairs=0 时，不能用这一轮判断声纹机制是否有效。

## 5. 如何读数

- summary.csv 和 summary.json 按配置汇总。标签形如 w300.max.0.2，分组行形如 ge4/w300.max.0.2。按句计数再汇总，避免平均会议百分比。各组可能重叠，不再相加。
- units 含全部输入行。与上一条已接纳行时间冲突的后到行保留原标签，不进入模型。显式 overlap 也不允许改判。excluded 单列数量。若上游已删掉 412 行，请先恢复完整输入和参考。
- rolling_pct 为散会前最后一次滚动后的草稿相对完整冻结账本的准确率。with_tail_pct 包含最后一个窗口，不能替代 win21 全会定稿。fix、brk、net 按唯一行终态算。brk_per_fix 无分母时为空。break_events 计算每次正确变错误，含后来修回的情况。
- acc_5s 至 acc_120s 从标签可用时刻计时，剔除到该时刻时已散会的行，同列 n_*s 是分母，delta_*s_pp 采用同一子集线上基线。duration_delta_pp 假设每行从可用时刻持续展示到散会，按行停留时间计算错误暴露减少量。它不代表真实屏幕可见时长。
- edits、multi_edit_rows、returns 分别统计会中修改次数、反复修改行数、回到原标签的次数。*.results.json 逐方案存放 [生效毫秒, 是否尾窗, [sn,0,1], 新编号]。
- scheduled、windows、skip、input_ms、wall_s、over_budget 分别记录会中调度数、执行数、跳过数、累计推理音频长度、reviewer 墙钟时间与超预算次数。合成 300 秒输入在默认固定步长下应有 16 个会中窗口，W60/120/300 对应 960/1770/2760 秒累计输入。同一窗口档不同策略共享成本，不能把各策略时间相加。
- *.trace.json 包含冻结账本、窗口、所有合法返回的提议、拒绝原因及可选参考。eligible_keys 可定位未获提议的行。CPU 扫描前会检查时序并逐条复现主日志。日志含身份和会议信息，输出到受控目录。只接收完整且含 index.json 的回放目录。

## 6. 实机边界

本地回放按音频时钟同步执行，应用时刻为窗口截止时刻。没有计入 GPU 排队、客户端接收和显示延迟。实机复用原 Meeting + RollingReview 异步入口，替换配置，仍需独立的后台执行器。会中只接收冻结行。宿主通过 sink 记录影子日志，超时、繁忙和压力按原路径跳过。trace_proposals 会增加日志体积，使用非阻塞日志队列。保留 win21 收尾、PIN 和版本协议，未接入部署侧 gRPC。上线前单独验证吞吐、真实到达抖动、终态不回退和历史行落包。
