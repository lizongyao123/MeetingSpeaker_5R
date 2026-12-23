# Win22 可配置的滚动说话人重判

首轮建议用 60 秒窗口、15 秒步长、5 秒右侧上下文。先比较同一批已经冻结的线上行在会议记录中的净变化。既有五轮字幕、声纹写入和收尾逻辑不变。未传入 RollingReview 或未指定 --rolling-log 时不启动第二路推理。

本仓库的基线是 MeetingSpeaker_5R 参考实现。部署侧的 win21 三路融合、gRPC、PIN 和 full128 原始录音不在仓内。自带单路使用原生 Nemotron 离线前向，可通过插件替换为部署侧重判器。对比窗口时固定后端和权重，切换后端另开实验。

## 快速检查

在仓库根目录执行。合成测试通过振幅模拟两位说话人，并在窗口移动时打乱轨道编号，只验证代码路径。

```bash
python -m pip install -e ".[rolling,test]"
python -m experiments.win22_smoke
python -m pytest -q
```

## 路径一，直接复用 win21 的线上账本

每个文件只放一场会议的一路单说话人行。准备 16 kHz 单声道 PCM16 WAV 和 online.jsonl。sn 可以不连续。时间均为相对录音起点的整数毫秒，按到达顺序输入互不重叠的区间。speaker 是已解开 rl=0 的线上编号字符串。arrival_ms 是这个线上标签实际可供使用的时间。禁止把收尾修订结果或未来重映射的身份提前填入。没有真实到达时间的实验只能作为近似分析。

```json
{"sn":136,"start_ms":1000,"end_ms":2100,"arrival_ms":3400,"speaker":"4"}
{"sn":137,"start_ms":2200,"end_ms":3300,"arrival_ms":4900,"speaker":"4","status":"assigned"}
```

status 缺省为 assigned。已知重叠行用 overlap 排除。未知身份用 UNKNOWN。每个 sn 一次，不要传原始增量修订包。多说话人分段的同一行走路径二。

可选 ref.json 按 sn 映射到固定的会议身份，例如 `{"136":"5","137":"4"}`。没有人工参考时去掉 --reference。评分只在决策全部结束后执行。输出路径须不存在。原生模型需按 README 安装兼容的模型依赖。

```bash
python -m experiments.win22_rows meeting.wav online.jsonl \
  --nemotron /models/Nemotron-3-Diarization \
  --window-s 60 --hop-s 15 --reference ref.json --output w60.json
```

换成 2 或 5 分钟时仅改 --window-s 为 120 或 300，输出换成 w120.json、w300.json。使用同一份 online.jsonl 和 ref.json。若希望等满 120 秒再开始，可同时指定 --warmup-s 120。

| 配置 | 默认 | 行为 |
|---|---:|---|
| window_s | 60 | 单次最大 PCM 时长，环形缓存随之分配 |
| hop_s | 15 | 两次启动间隔，须小于等于窗口减右上下文 |
| warmup_s | 60 | 首次触发，早期窗口可短于最大长度 |
| right_context_s | 5 | 最新 5 秒只提供证据，暂缓改判 |
| budget_s | 8 | 实时后台任务从提交到取回的时间预算，含排队 |

配置在 [rolling_win22.yaml](../rolling_win22.yaml)，命令行覆盖 YAML。第 60 秒使用 [0,60) 的 PCM，允许修改结束时间不晚于第 55 秒的完整已冻结行。第 75 秒使用 [15,75)，允许改到第 70 秒。稳定阶段首次复判通常还要等待 5 至 20 秒，加上线上冻结、排队和计算时间。跨左边界的句子不会截断后投票。句子长于可用窗口、冻结过晚或始终缺少锚点时沿用线上结果。

300 秒录音在第 60 至 285 秒执行 16 个会中时间点。第 300 秒单独按尾窗处理。恰好 60 秒的录音只有尾窗。不能用截断成一分钟的文件验证会中收益。完整录音小于 warmup_s 时同样只有尾窗。

### 读结果

- report.windows 是实际会中重判次数，空窗不计。review_seconds 是会中推理函数累计墙钟耗时，包含 CPU 工作。
- baseline_correct、baseline_pct 使用同一批线上冻结行。rolling_only 只叠加会中窗口。with_tail 再叠加最后一个窗口，未进行 win21 整会定稿。两者都以完整冻结账本为分母，不能当作实时首屏准确率。
- edit_events 计会中修改次数。changed、fix、brk、net 按唯一行终态计算。核验净改对数等于正确数之差。汇总多会用 sum(net) / sum(units) × 100，保持同一批测试会和同一映射。
- minutes 的 round_id 对应 sn。speaker 为原标签，rolling 和 with_tail 分别为两种终态。log 含每轮截止点、候选数和实际修改的前后编号、置信度与分差。文件含会议信息，请保存在本地受控目录。
- 同步回放按音频前缀截断，未模拟队列和真实发布耗时。会中最后几次任务是否赶得及下发，需通过实际异步回放验证。超预算时应看跳过比例和在线积压。

## 路径二，重放现有五轮服务

使用仓库原有字词 ASR 格式。支持原有 --plugin，也可使用内置 Nemotron 和 ResNet34。插件需要提供 review_window(job) 或 window_probs(pcm) 字典项，或使 diarizer 实现 offline(pcm)。

```bash
python -m streamid.replay meeting.wav asr.jsonl \
  --nemotron /models/Nemotron-3-Diarization --resnet /models/resnet34.pt \
  --rolling-config rolling_win22.yaml --rolling-log roll60.jsonl > events60.jsonl
python -m experiments.win22_score events60.jsonl roll60.jsonl --minutes minutes60.json
```

可额外给评分器传 --reference segments.json。格式为 [`{"round_id":1,"first":0,"stop":3,"speaker":"G0001"}`] 的 JSON 数组，必须和 events 中最终合并后的 segments 一一对应。此处单位与 win20 原子词段可能不同。两次启动使用不同输出文件。

## 映射和保护

内置 FrameReviewer 将 10 ms 独立概率按完整冻结行求均值。拒绝高重叠、低置信和小分差的证据。只用本窗原始已分配行建立轨道和全局 ID 的时长矩阵，单行贡献上限 3 秒。默认至少两轮、合计 2 秒、按行和列计算的纯度都达到 70%，才可参与匈牙利匹配。允许槽位无匹配。每窗重新对齐到线上全局编号。局部轨号不直接上屏，已改过的标签不进入锚点。重复窗口只接受更大的分差。阈值是待验证的实验起点。

这条路径复用线上 ResNet34 形成的全局身份，不创建新库，不回写声纹。缺乏独立锚点、整窗同错、跨窗长期缺席和同时说话仍需保留原引擎的能力。一次只评测一个窗口尺度，不同时开启多路回放。

## 接入部署侧的三路重判

路径一把 --nemotron 替换为 --plugin my_backend。插件导出 build_reviewer(args)，返回接受一个 Window 的可调用对象。路径二在原 build(args) 返回值中增加 review_window。宿主负责把三路结果对齐回已有的全局编号，并把局部毫秒偏移还原为原时钟。以下为适配示意，run_existing_pass 由本地服务实现。

```python
from streamid.rolling import Proposal

def build_reviewer(args):
    def review(job):
        # job.audio 是 16 kHz 只读快照，行时间为会议绝对毫秒
        intervals = [(r.key, r.start_ms-job.start_ms, r.end_ms-job.start_ms,
                      r.speaker) for r in job.rows]
        predictions = run_existing_pass(job.audio, intervals)
        return [
            Proposal(r.key, str(predictions[r.key].global_id),
                     predictions[r.key].confidence, predictions[r.key].margin)
            for r in job.rows if job.eligible(r) and r.key in predictions
        ]
    return review
```

每个键最多一个提案，目标必须是本窗口原始锚点之一。分数在 [0,1] 内。不要直接传未经校准的余弦值。违规批次整体拒绝。原服务不得在插件内部发送修订或修改线上模型缓存。

## 真实会议异步接入

```python
from streamid import Meeting
from streamid.rolling import WindowConfig, FrameReviewer, RollingReview

review = RollingReview(WindowConfig.load("rolling_win22.yaml"),
                       FrameReviewer(background_model.offline),
                       minutes_queue.put_nowait, executor=background_pool)
meeting = Meeting(diarizer, encode, config=online_config, rolling=review)
```

每会单写者，使用宿主提供的限流线程池和独立后台模型上下文。sink 在会议线程上执行，生产接入时需要自行处理队列满和持久化失败。每会最多一个未完成任务。过载、忙碌、超时、提交失败或后台异常写 skip。已启动的 GPU kernel 无法通过 Future.cancel 强行终止，过期结果丢弃，任务结束前不再提交。结束时不等待工作线程，也不再发布未完成的结果。保留宿主原有会尾定稿。对比完成前只写独立日志，不向 gRPC 客户端推送历史修订。移除 rolling 参数即可回退。
