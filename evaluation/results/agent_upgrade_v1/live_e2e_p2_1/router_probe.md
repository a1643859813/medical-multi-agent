# DeepSeek Thinking Mode & Router 64-Token Truncation Probe (P2.1)

- **Model**: `deepseek-flash` (`https://api.deepseek.com/v1`)
- **Purpose**: Verify whether `deepseek-flash` enables thinking mode by default and whether `ROUTER_MAX_TOKENS = 64` causes `finish_reason="length"` JSON truncation.

## Probe Results

| Config | `max_tokens` | `extra_body` | Query | `finish_reason` | `content_len` | `reasoning_len` | Parse OK | Route / Error |
|---|---:|---|---|---|---:|---:|---|---|
| `default_64` | 64 | `None` | 我心悸3天了 | `stop` | 84 | **95** | True | `symptom_collection` |
| `default_64` | 64 | `None` | 药物性肝损伤DILI因果评估推荐使用什么量表？ | **`length`** | **0** | **339** | **False** | `ValueError: router reply must contain JSON text` |
| `default_64` | 64 | `None` | 慢性肾脏病患者每日食盐和钠摄入应该控制在多少？ | **`length`** | **0** | **315** | **False** | `ValueError: router reply must contain JSON text` |
| `thinking_disabled_64` | 64 | `{"thinking": {"type": "disabled"}}` | 我心悸3天了 | `stop` | 83 | **0** | True | `symptom_collection` |
| `thinking_disabled_64` | 64 | `{"thinking": {"type": "disabled"}}` | 药物性肝损伤DILI因果评估推荐使用什么量表？ | `stop` | 83 | **0** | True | `clinical_guideline` |
| `thinking_disabled_64` | 64 | `{"thinking": {"type": "disabled"}}` | 慢性肾脏病患者每日食盐和钠摄入应该控制在多少？ | `stop` | 83 | **0** | True | `clinical_guideline` |
| `thinking_disabled_160` | 160 | `{"thinking": {"type": "disabled"}}` | 我心悸3天了 | `stop` | 83 | **0** | True | `symptom_collection` |
| `thinking_disabled_160` | 160 | `{"thinking": {"type": "disabled"}}` | 药物性肝损伤DILI因果评估推荐使用什么量表？ | `stop` | 83 | **0** | True | `clinical_guideline` |
| `thinking_disabled_160` | 160 | `{"thinking": {"type": "disabled"}}` | 慢性肾脏病患者每日食盐和钠摄入应该控制在多少？ | `stop` | 83 | **0** | True | `clinical_guideline` |

## Root-Cause Conclusion

1. `deepseek-flash` **enables thinking mode by default**, emitting `reasoning_content` (95–339 chars) that consumes the `max_tokens` budget before any `content` JSON is produced.
2. Under `ROUTER_MAX_TOKENS = 64` without `thinking={"type": "disabled"}`, 2/3 queries hit `finish_reason="length"` with `content_len=0`, directly causing `ValueError: router reply must contain JSON text`.
3. Passing `extra_body={"thinking": {"type": "disabled"}}` eliminates `reasoning_content` (`reasoning_len=0`), restoring `finish_reason="stop"` and 3/3 valid JSON parsing at both `max_tokens=64` and `max_tokens=160`.
4. Raising `ROUTER_MAX_TOKENS` to `128` provides additional headroom against verbose/fenced JSON while keeping router calls fast.
