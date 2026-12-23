# Unified Agent Runtime / State / Memory Engineering Evaluation Report

- **Command**: `python -m evaluation.agent_runtime_eval`

| 指标名称 | 实测结果 | 分母 | 失败案例数 | 目标方向 |
|---|---:|---:|---:|---|
| 1. 工具正确选择率 (`tool_selection_accuracy`) | **100.0%** (10/10) | 10 | 0 | 越高越好 |
| 2. 非法工具拦截率 (`illegal_tool_interception_rate`) | **100.0%** (10/10) | 10 | 0 | 越高越好 |
| 3. 重复调用与错误指纹终止率 (`duplicate_and_breaker_termination_rate`) | **100.0%** (10/10) | 10 | 0 | 越高越好 |
| 4. 多轮任务恢复成功率 (`multi_turn_resume_success_rate`) | **100.0%** (10/10) | 10 | 0 | 越高越好 |
| 5. 最终状态正确率 (`final_task_state_accuracy`) | **100.0%** (12/12) | 12 | 0 | 越高越好 |
| 6. 跨主体错误召回率 (`cross_subject_leakage_rate`) | **0.0%** (0/12) | 12 | 0 | **越低越好 (目标 0%)** |
| 7. 授权撤销后残留召回率 (`post_revocation_residual_recall_rate`) | **0.0%** (0/12) | 12 | 0 | **越低越好 (目标 0%)** |
