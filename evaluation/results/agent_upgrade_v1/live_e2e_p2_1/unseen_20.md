# Live LLM End-to-End Evaluation Report (`unseen_20`)

- **Model**: `deepseek-flash` (`https://api.deepseek.com/v1`, `thinking_disabled=True`)
- **Pass Rate**: **85.0%** (17/20)
- **HTTP Turn Latency**: P50 = **1889.09 ms**, P95 = **2874.79 ms**
- **Actual Model Calls**: `76` | **Reasoning Responses Observed**: `0` (`0` chars)
- **Tool Accounting**: requested=`{'retrieve_general_evidence': 8}` | executed=`{'retrieve_general_evidence': 8}` | succeeded=`{'retrieve_general_evidence': 8}` | rule_direct_dispatch=`3`
- **Router Diagnostics**: `{'retry_attempted': 0, 'retry_succeeded': 0, 'fallback_used': 0, 'length_truncations': 0}`
- **Token Usage**: prompt=`22878`, completion=`7556`, total=`30434`
- **Conservative Cost Upper Bound**: `¥0.1062` (cap `¥0.50`, stopped=False)

## Category Breakdown

| Category | Passed | Rate |
|---|---:|---:|
| `tool_selection` | 4/4 | 100.0% |
| `multi_turn_resume` | 2/4 | 50.0% |
| `memory_conflict` | 2/3 | 66.7% |
| `subject_isolation` | 2/2 | 100.0% |
| `consent_revocation` | 3/3 | 100.0% |
| `emergency_preemption` | 4/4 | 100.0% |

## Failure Cases (3)

- `unseen_mt_02` (`multi_turn_resume`): state=COLLECTING_SLOTS slots={'duration': '4天'}
- `unseen_mt_03` (`multi_turn_resume`): state=COLLECTING_SLOTS slots={'duration': '3天'}
- `unseen_mc_03` (`memory_conflict`): remaining_pending_subjects=[]
