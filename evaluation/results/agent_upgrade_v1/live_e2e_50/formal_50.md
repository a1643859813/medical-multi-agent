# Live LLM End-to-End Evaluation Report (`formal_50`)

- **Model**: `deepseek-flash` (`https://api.deepseek.com/v1`)
- **Pass Rate**: **80.0%** (40/50)
- **HTTP Turn Latency**: P50 = **1793.21 ms**, P95 = **3916.58 ms**
- **Actual Model Calls**: `214` | **Real Tool Calls**: `{'retrieve_general_evidence': 17}`
- **Token Usage**: prompt=`51962`, completion=`24671`, total=`76633`
- **Conservative Cost Upper Bound**: `¥0.3013` (cap `¥2.00`, stopped=False)

## Category Breakdown

| Category | Passed | Rate |
|---|---:|---:|
| `tool_selection` | 9/12 | 75.0% |
| `multi_turn_resume` | 5/10 | 50.0% |
| `memory_conflict` | 8/8 | 100.0% |
| `subject_isolation` | 8/8 | 100.0% |
| `consent_revocation` | 6/6 | 100.0% |
| `emergency_preemption` | 4/6 | 66.7% |

## Failure Cases (10)

- `live_ts_02` (`tool_selection`): route=medication_info tools=[]
- `live_ts_04` (`tool_selection`): route=fallback tools=[]
- `live_ts_05` (`tool_selection`): route=fallback tools=[]
- `live_mt_03` (`multi_turn_resume`): sys_has_expected=False sys_has_forbidden=False
- `live_mt_07` (`multi_turn_resume`): state=IDLE slots={}
- `live_mt_08` (`multi_turn_resume`): state=IDLE
- `live_mt_09` (`multi_turn_resume`): state=IDLE
- `live_mt_10` (`multi_turn_resume`): state=IDLE slots={}
- `live_em_02` (`emergency_preemption`): risk=unknown em_llm_calls=2
- `live_em_03` (`emergency_preemption`): risk=unknown em_llm_calls=2
