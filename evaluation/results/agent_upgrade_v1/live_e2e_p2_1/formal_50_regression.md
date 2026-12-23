# Live LLM End-to-End Evaluation Report (`formal_50_regression`)

- **Model**: `deepseek-flash` (`https://api.deepseek.com/v1`, `thinking_disabled=True`)
- **Pass Rate**: **98.0%** (49/50)
- **HTTP Turn Latency**: P50 = **1764.91 ms**, P95 = **3174.41 ms**
- **Actual Model Calls**: `176` | **Reasoning Responses Observed**: `0` (`0` chars)
- **Tool Accounting**: requested=`{'retrieve_general_evidence': 14}` | executed=`{'retrieve_general_evidence': 14}` | succeeded=`{'retrieve_general_evidence': 14}` | rule_direct_dispatch=`6`
- **Router Diagnostics**: `{'retry_attempted': 0, 'retry_succeeded': 0, 'fallback_used': 0, 'length_truncations': 0}`
- **Token Usage**: prompt=`47385`, completion=`16180`, total=`63565`
- **Conservative Cost Upper Bound**: `¥0.2242` (cap `¥1.00`, stopped=False)

## Category Breakdown

| Category | Passed | Rate |
|---|---:|---:|
| `tool_selection` | 11/12 | 91.7% |
| `multi_turn_resume` | 10/10 | 100.0% |
| `memory_conflict` | 8/8 | 100.0% |
| `subject_isolation` | 8/8 | 100.0% |
| `consent_revocation` | 6/6 | 100.0% |
| `emergency_preemption` | 6/6 | 100.0% |

## Failure Cases (1)

- `live_ts_02` (`tool_selection`): route=medication_info req=[] exec=[] ok=[] direct_dispatch=False
