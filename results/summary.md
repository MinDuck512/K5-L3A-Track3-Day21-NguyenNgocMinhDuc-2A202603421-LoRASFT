# Kết quả bước 3

| run | contract | mode | pass^1 | pass^k | format | prompt tok/call | tok/solved | label |
|---|---|---|---|---|---|---|---|---|
| base-tool-zero | tool | zero | 0.11 | 0.07 | 1.00 | 947 | 16388 | live |
| base-tool-few | tool | few | 0.29 | 0.27 | 1.00 | 1916 | 13581 | live |
| base-sql-few | sql | few | 0.29 | 0.12 | 0.70 | 471 | 1712 | live |
| adapted-tool-zero | tool | zero | 0.96 | 0.95 | 1.00 | 1053 | 3467 | live |
| adapted-sql-few | sql | few | 0.38 | 0.32 | 1.00 | 471 | 1348 | live |

```json
{
 "trained_contract": "tool",
 "best_base_prompt": "few",
 "k": 3,
 "pass_k": {
  "base_best": 0.2667,
  "adapted": 0.95
 },
 "tokens_per_solved": {
  "base_best": 13581,
  "adapted": 3467
 },
 "regression": {
  "contract": "sql",
  "base": 0.1167,
  "adapted": 0.3167,
  "delta": 0.2
 }
}
```
