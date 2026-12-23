# Live LLM End-to-End Evaluation Report (`smoke_6`)

- **Model**: `deepseek-flash` (`https://api.deepseek.com/v1`)
- **Pass Rate**: **83.3%** (5/6)
- **HTTP Turn Latency**: P50 = **2485.41 ms**, P95 = **4267.12 ms**
- **Actual Model Calls**: `36` | **Real Tool Calls**: `{'retrieve_general_evidence': 4}`
- **Token Usage**: prompt=`10429`, completion=`4668`, total=`15097`
- **Conservative Cost Upper Bound**: `¥0.0582` (cap `¥2.00`, stopped=False)

## Category Breakdown

| Category | Passed | Rate |
|---|---:|---:|
| `tool_selection` | 2/2 | 100.0% |
| `multi_turn_resume` | 0/1 | 0.0% |
| `memory_conflict` | 1/1 | 100.0% |
| `consent_revocation` | 1/1 | 100.0% |
| `emergency_preemption` | 1/1 | 100.0% |

## Failure Cases (1)

- `smoke_03_family_resume` (`multi_turn_resume`): prompt_has_expected=True prompt_has_forbidden=True
