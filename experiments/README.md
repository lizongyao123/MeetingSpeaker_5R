# 会话尾改判的配对回放

仅作离线分析。无需第三方依赖。逐场会议记录全部可评分单元，含未改动的正确句、错误句和 UNKNOWN，不能仅导出改判样本。每份文件只放同一批会议、同一版本和评分单位。固定转写、分句、音频时间、全局身份映射、在线库快照和帧输出。在线与离线槽位必须先映射到同一套稳定 ID。不能对每个实验臂单独重算最优匹配。

从项目根目录运行以下命令。

~~~bash
python -m unittest discover -s experiments -v
python experiments/tail_ablation.py experiments/example.jsonl --bootstrap 2000
python experiments/tail_ablation.py your_trace.jsonl > report.json
~~~

## 逐句字段

- meeting、unit 为字符串，组合后唯一。gold 是人工参考，online 是在线原判，stock 是当前会话尾的最终判决，proposal 是门控前提议。统一用字符串表示身份，未知为 UNKNOWN。缺失人工参考的单元应在所有实验中共同排除并记录数量。
- vp 为 online、proposal、undecided、conflict、missing 之一。online 表示可信声纹证据支持原判，proposal 表示支持提议，undecided 表示已运行但无决定，conflict 表示证据相互矛盾，missing 表示缺失或超时。禁止把明确反对或未执行当作未决放行。
- only_vp_block 为布尔值。必须在完整判决链路中仅移除未决否决项后确实能通过，且原本保留在线结果，提议有效且不同于原判。日志只给第一条拒绝原因时，要先补跑其他检查。
- frame_pass 是当前版本在开发集预先锁定的帧证据要求，可含 fmargin 和 cov。stable 表示候选在小幅左右移窗、边界裁切后及槽位映射上保持稳定。短句裁剪剩余证据不够，不能直接判为稳定。overlap_risk 表示重叠或多说话人混入风险。不要用真值设置这些字段。
- online_anchor_valid 要求在线决策当时存在可追溯的高纯注册或历史样本支持，原判相对竞争者有足够声纹分差，排除当前片段及其重叠切片，排除会话尾反写样本。只凭在线结果标签、声纹 max 或库非空不算有效。若 stock 与 proposal 不同，应针对实际将要覆盖原判的候选核验。原先无声纹日志时不能假定为真。
- 可选 online_error、stock_error 是各自评分后的分类，如 near、far、lag、edge、overlap、ok。只用于迁移统计，决策不读取。建议保证类别互斥且穷尽，其他错归记为 other。若原任务允许重叠标签，应另算多标签统计。

## 解释结果

| 实验臂 | 决策 |
|---|---|
| online | 沿用线上原判 |
| stock | 沿用当前会话尾结果 |
| unlock_all | 只移除未决否决，复现宽松反事实 |
| unlock | 未决为唯一拦截、帧门通过、稳定且无重叠风险时放行 |
| protect | 声纹明确支持在线且锚点独立可靠时，保护在线已知身份 |
| both | 同时应用 unlock 和 protect，保护优先 |

比较为每个单元一票，正值代表改善。net = fix − brk = 原错误数 − 新错误数。wrong_to_wrong 只计迁移，不产生净收益。pp 的分母是全体可评分单元。paired_meeting_ci95_pp 按会议有放回配对抽样，单场返回 null。还要检查 meetings_won 和 meetings_lost，防止少量长会议主导收益。分桶时不要先按在线错误筛选再计算改坏率。

冻结提议时 unlock 只作用于未改判的行，protect 只改变已改判的行。两者在本脚本的固定候选下互斥，interaction_units 应为零。这是账目校验，不代表线上无交互。如果改判会影响声纹写入、后续候选、身份映射或联合解码，必须另跑四条独立的按时序全链路回放，重新估算交互。最终版与线上对比看 online->both，增量看 stock->both。

示例文件为构造数据。脚本不加载真实模型，不替代在线声纹仲裁，不估计未知现场收益。首次试验先复现 stock 的逐句结果、被拦截集合及评分口径，再解读增量。
