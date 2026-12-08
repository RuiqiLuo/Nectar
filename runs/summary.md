# Results summary

## heldout_topics

| run | eos_rate | empty_rate | repeat4 | mentions_topic | form_line_count_ok | rhyme_score | mean_lines |
|---|---|---|---|---|---|---|---|
| base_1.4b | 0.247 | 0.101 | 0.023 | 0.158 | 0.259 | 0.007 | 17.299 |
| sft_410m | 1.000 | 0.000 | 0.000 | 0.030 | 0.796 | 0.033 | 10.375 |
| sft_1.4b | 1.000 | 0.000 | 0.000 | 0.025 | 0.889 | 0.020 | 10.830 |
| grpo_1.4b | 1.000 | 0.000 | 0.000 | 0.928 | 0.994 | 0.021 | 10.373 |

## other_categories

| run | eos_rate | empty_rate | repeat4 | mentions_topic | form_line_count_ok | rhyme_score | mean_lines |
|---|---|---|---|---|---|---|---|
| base_1.4b | 0.283 | 0.083 | 0.035 | 0.283 | 0.233 | 0.025 | 17.450 |
| sft_410m | 1.000 | 0.000 | 0.000 | 0.117 | 0.867 | 0.000 | 10.383 |
| sft_1.4b | 1.000 | 0.000 | 0.000 | 0.133 | 0.967 | 0.000 | 11.117 |
| grpo_1.4b | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 | 0.009 | 11.300 |

## heldout_phrasings

| run | eos_rate | empty_rate | repeat4 | mentions_topic | form_line_count_ok | rhyme_score | mean_lines |
|---|---|---|---|---|---|---|---|
| base_1.4b | 0.267 | 0.207 | 0.016 | 0.267 | 0.222 | 0.000 | 13.793 |
| sft_410m | 1.000 | 0.000 | 0.000 | 0.044 | 0.926 | 0.076 | 10.800 |
| sft_1.4b | 1.000 | 0.000 | 0.000 | 0.015 | 0.926 | 0.000 | 11.726 |
| grpo_1.4b | 1.000 | 0.000 | 0.001 | 0.867 | 1.000 | 0.013 | 10.985 |

## same_seed (distinct first lines across 20 topics, same seed; 1.0 = topic changes the poem)

- base_1.4b: 0.80
- sft_410m: 0.80
- sft_1.4b: 0.90
- grpo_1.4b: 1.00
- sft_410m val loss: 3.554 -> 2.579
- sft_1.4b val loss: 3.298 -> 2.248
