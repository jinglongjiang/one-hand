# E6　先空间后时间的八种方案

主协议、原开局、固定五人训练，末轮 PPO，s101–105，每场每种子 500 局。六场列为成功率 %，顺序为 circle_r4_h5、square_w10_h10、circle_r4_h10、square_w10_h20、circle_r6_h12、square_w14_h20。外推为后五场等权，S/C/T 为成功、碰撞、超时百分比。差值统一对主表 B，单位为百分点，区间同 E1 的成组配对法。每行来源中 {} 取种子，{scene} 取场名。

|方案|5C|10S|10C|20S|12C|20S宽|外推 S/C/T|外推成功差 [95% CI]|逐局来源|
|---|---:|---:|---:|---:|---:|---:|---|---|---|
|mean|85.44|14.32|46.12|0.60|25.60|2.72|17.87 / 81.92 / 0.21|+0.00 [+0.00, +0.00]|/home/abc/temp/paper4-transformer/p0/B/results-full/runs/full-s{}-eval/ppo/{scene}/0-500/cases.jsonl|
|max|89.76|19.96|69.08|2.44|36.16|4.64|26.46 / 70.05 / 3.50|+8.58 [+5.92, +11.51]|/home/abc/temp/paper4-transformer/p0/H6/abl-pool/full-max-s{}-eval/ppo/{scene}/0-500/cases.jsonl|
|smax|86.40|14.76|57.20|0.88|35.24|3.36|22.29 / 77.35 / 0.36|+4.42 [+2.83, +6.15]|/home/abc/temp/paper4-transformer/p0/E-results/laptop/runs/full-smax-s{}-eval/ppo/{scene}/0-500/cases.jsonl|
|sgmax|86.08|15.16|61.92|0.72|29.20|2.48|21.90 / 74.71 / 3.39|+4.02 [-3.29, +10.97]|/home/abc/temp/paper4-transformer/p0/E-results/school/runs/full-sgmax-s{}-eval/ppo/{scene}/0-500/cases.jsonl|
|lse|88.64|14.56|51.44|0.72|32.48|2.36|20.31 / 79.55 / 0.14|+2.44 [-0.04, +4.54]|/home/abc/temp/paper4-transformer/p0/E-results/local/runs/full-lse-s{}-eval/ppo/{scene}/0-500/cases.jsonl|
|pma|89.32|21.44|66.16|2.32|37.68|5.32|26.58 / 68.48 / 4.94|+8.71 [+5.74, +12.94]|/home/abc/temp/paper4-transformer/p0/E-results/4090/runs/full-pma-s{}-eval/ppo/{scene}/0-500/cases.jsonl|
|group|89.80|20.68|63.36|2.20|40.20|3.24|25.94 / 73.10 / 0.97|+8.06 [+6.06, +10.10]|/home/abc/temp/paper4-transformer/p0/G-results/local/runs/full-group-s{}-eval/ppo/{scene}/0-500/cases.jsonl|
|ego|87.44|15.64|56.72|1.40|26.00|2.88|20.53 / 77.87 / 1.60|+2.66 [-0.57, +5.56]|/home/abc/temp/paper4-transformer/p0/E-results/local/runs/full-ego-s{}-eval/ppo/{scene}/0-500/cases.jsonl|

pma 历史同机对照为 /home/abc/temp/paper4-transformer/p0/E-results/4090/runs/full-mean-s{}-eval/ppo/{scene}/0-500/cases.jsonl，相对该母体为 +5.67 pp。所有数据均来自本地存档。逐局初态与主表核对，训练机器差异仍可能混杂。

mean 为 B，max 逐通道取最大，smax 取绝对值最大者并保留符号，sgmax 先做 sparsemax 门控再逐通道取最大，lse 是可学习逐通道温度的 log-mean-exp，pma 是机器人查询的 sparsemax 加权和。group 同时改为空间分组注意力、组内均值和组间机器人查询。ego 保留均值，仅换自车坐标表示。后两行不能解释为单独替换池化的效果。max 行不含时间优先或汇聚开局。

实现见 /home/abc/temp/paper4-transformer/p0/H6/opponents3-src/p4/prototypes/kinematic_handoff/pooling.py。表为已有结果横比，无新增训练或晋级裁决。
