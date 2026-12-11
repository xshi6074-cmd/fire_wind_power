# Chronos-2 适配范围对照

36 个新训练，D14/30/90 × H1/4/24h × 四臂。两风场按原单场实验清单共同训练并分别评分，使用原始清洗、风速 NWP 残差、432 点历史和 +7h 天气可用性。每个配置从原始底座独立开始。

| 臂 | 更新参数 |
| --- | --- |
| joint_lora | 96 个 Q/K/V/O 与最后预测输出层同时 LoRA，r8/alpha16 |
| qkvo_full | 96 个 Q/K/V/O 的原始参数 |
| output_full | output_patch_embedding.output_layer 的原始参数 |
| joint_full | 上述两组原始参数 |

选定层全参数微调保持其他层冻结。训练沿用 lr1e-5、有效 batch32、最多30epoch、至少3epoch、patience5、最多30000优化步。seed42，为单种子范围对照。复用原 QKVO/输出层 LoRA 产物须核对相同 D/H、预算和清单，不混用300步结果。

复用服务器 coldstart.train_lora 和 eval_short，仅在进程内替换适配、检查点保存与重载接口；源文件不改。全参数臂保存选定原始张量，加载到相同版本底座。评分仍从原始共同标签与 mask 合并。正式运行前四臂均须通过真实样本一步更新、冻结权重不变、联合两组均更新及重载一致性检查。正式训练增加非有限梯度拦截。

服务器运行目录为 /data2/zian/kp_runs/parameter-scope-20261210，初始GPU0/1/2/3，一卡一臂，每臂串行9配置。后续调度调整为GPU0当前格跑完，其余joint_lora格从gpu_map.json读取GPU4，其他三臂不变。status_*.json 为简短状态，详细输出在各臂日志。ACCEPTED 为验收后开始训练的门控文件。
