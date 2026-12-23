# MeetingSpeaker 5R

**[Win24 实时五轮接入与实验](docs/Win24_ZH.md)** · [独立配置](live_win24.yaml) · [配对回放](experiments/win24.py)

使用 RealtimeMeeting 或 RealtimeSession 启用新路径，原 Meeting 保持不变。无权重冒烟运行 `python -m experiments.win24 --demo --out win24_out_demo`。

**[Win23 多窗口本地验证指南](docs/Win23_ZH.md)** · [实验配置](rolling_win23.yaml) · [批量回放与 CPU 对照](experiments/win23.py)

运行 `python -m experiments.win23 --demo --out win23_out_demo`，验证固定步长、跨窗投票与重复修订统计。切换实验不改变默认五轮字幕。

**[Win22 滚动重判与试跑](docs/Win22_ZH.md)** · [60 秒配置](rolling_win22.yaml) · [固定线上账本回放](experiments/win22_rows.py)

默认保持原有五轮字幕行为。首轮建议在原始 5 分钟录音上用 60 秒窗口、15 秒步长、5 秒右上下文生成独立会议记录。运行 `python -m experiments.win22_smoke` 可用合成音频验证 60、120、300 秒三个窗口。需要安装 `.[rolling]` 或 `.[test]`。

**[win20 弱候选补判、L2 状态回放与块级纪要](docs/Win20_ZH.md)** · [四轨新配置](speaker_rec_win20_4slot.yaml) · [四轨对照](speaker_rec_win19_4slot.yaml)

**[win19 接入与验证](docs/Win19_ZH.md)** · [4 轨影子配置](speaker_rec_win19_4slot.yaml) · [30 分钟合成回放](experiments/win19_smoke.py)

新版默认关闭额外同步声纹计算。短句补算和半段校验仅在显式分配预算后启用。多尺度重建由宿主调度，详见 win19 接入说明。

[五轮流式升级、协议适配与回放验证](docs/Streaming_Evidence_ZH.md)

用于长时会议的流式说话人识别系统。融合 ASR 字词时间戳、换人标记、Nemotron-3 分轨活动和 ResNet34-LM 声纹。最近五轮非空 ASR 结果可修订，冻结后的高质量语音用于维护会内声纹库。

[完整设计文档与接入示例](docs/MeetingSpeaker_Design_ZH.md) · [参数配置](speaker_rec.yaml) · [模型适配示例](examples/private_backend.py) · [测试说明](TEST_RESULTS.txt)

## 本地自检

推荐 Python 3.12。模拟回放无需下载模型。

```bash
python -m pip install -e ".[test]"
python -m examples.demo
python -m streamid.evaluate demo_out/reference.json demo_out/events.jsonl
python -m pytest -q
```

## 真实会议接入

- 在独立环境安装与目标硬件匹配的 PyTorch 和 torchaudio，再安装 `python -m pip install -e ".[models,test]"` 所需依赖。
- 从 [Meeting](streamid/live.py) 接入实时 PCM 和 ASR 回调。每场会议使用独立实例。已运行分轨服务时可直接向 [Session](streamid/session.py) 送入活动概率。
- 使用 [回放工具](streamid/replay.py) 比较固定字词序列的身份归属。使用 [历史声纹提纯工具](streamid/purify.py) 前，先确认目标锚点和原始时间轴。
- 模型权重、私有判同函数和真实会议录音均需自行提供。自动化测试验证功能逻辑与接口，真实识别质量需用现场数据标定。

## AliMeeting 会话尾改判实验

[配对回放说明](experiments/README.md)涵盖未决声纹放行、在线身份保护及联合策略的对照评测。示例只含构造数据。

```bash
python -m unittest discover -s experiments -v
python experiments/tail_ablation.py experiments/example.jsonl
```
