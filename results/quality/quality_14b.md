# Generation quality, 14B (oracle meta-llama/Llama-3.1-8B)

Paired differences are watermarked minus unwatermarked on the same prompt and seed; [95% bootstrap CI].

| data | lang | method | n | median PPL | Δ log PPL [CI] | rel | Δ rel [CI] | distinct-2 | loops | tokens | share | switch | in target |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| flores | en | kgw | 200 | 4.35 | 0.178 [0.155, 0.202] | 0.71 | -0.000 [-0.011, 0.010] | 0.96 | 0.03 | 219 | – | – | 1.00 |
| flores | en | nowm | 200 | 3.62 |  | 0.71 |  | 0.96 | 0.01 | 219 | – | – | 0.99 |
| flores | en | sirm | 200 | 4.11 | 0.137 [0.112, 0.160] | 0.70 | -0.007 [-0.018, 0.003] | 0.96 | 0.03 | 219 | – | – | 0.99 |
| flores | en | unigram | 200 | 4.20 | 0.163 [0.140, 0.189] | 0.70 | -0.002 [-0.013, 0.009] | 0.96 | 0.01 | 219 | – | – | 0.99 |
| flores | en | xsir | 200 | 4.20 | 0.148 [0.125, 0.171] | 0.70 | -0.002 [-0.012, 0.009] | 0.96 | 0.01 | 220 | – | – | 0.99 |
| flores | es | kgw | 200 | 3.74 | 0.118 [0.094, 0.144] | 0.75 | -0.015 [-0.028, -0.001] | 0.96 | 0.01 | 220 | – | – | 1.00 |
| flores | es | nowm | 200 | 3.32 |  | 0.77 |  | 0.96 | 0.01 | 220 | – | – | 1.00 |
| flores | es | sirm | 200 | 3.71 | 0.121 [0.096, 0.148] | 0.76 | -0.008 [-0.020, 0.004] | 0.96 | 0.03 | 220 | – | – | 1.00 |
| flores | es | unigram | 200 | 3.73 | 0.110 [0.086, 0.133] | 0.76 | -0.007 [-0.019, 0.006] | 0.95 | 0.03 | 219 | – | – | 1.00 |
| flores | es | xsir | 200 | 3.65 | 0.098 [0.075, 0.122] | 0.76 | -0.005 [-0.018, 0.008] | 0.96 | 0.02 | 220 | – | – | 1.00 |
| flores | hi | kgw | 200 | 4.55 | 0.165 [0.119, 0.214] | 0.61 | -0.033 [-0.055, -0.012] | 0.05 | 0.00 | 220 | – | – | 0.99 |
| flores | hi | nowm | 200 | 3.84 |  | 0.64 |  | 0.07 | 0.00 | 220 | – | – | 1.00 |
| flores | hi | sirm | 200 | 4.77 | 0.144 [0.098, 0.189] | 0.62 | -0.023 [-0.044, -0.001] | 0.08 | 0.00 | 220 | – | – | 1.00 |
| flores | hi | unigram | 200 | 5.42 | 0.307 [0.256, 0.354] | 0.59 | -0.048 [-0.069, -0.028] | 0.05 | 0.00 | 220 | – | – | 0.99 |
| flores | hi | xsir | 200 | 4.34 | 0.114 [0.071, 0.160] | 0.61 | -0.031 [-0.051, -0.009] | 0.07 | 0.00 | 220 | – | – | 1.00 |
| gluecos | en | kgw | 141 | 7.05 | 0.106 [0.031, 0.178] | 0.63 | 0.006 [-0.014, 0.026] | 0.95 | 0.02 | 192 | 0.00 | 0.00 | – |
| gluecos | en | nowm | 141 | 6.32 |  | 0.62 |  | 0.96 | 0.00 | 194 | 0.00 | 0.00 | – |
| gluecos | en | sirm | 141 | 6.28 | -0.018 [-0.086, 0.053] | 0.62 | 0.002 [-0.014, 0.018] | 0.96 | 0.02 | 195 | 0.00 | 0.00 | – |
| gluecos | en | unigram | 141 | 6.20 | -0.016 [-0.085, 0.054] | 0.63 | 0.011 [-0.007, 0.028] | 0.95 | 0.03 | 195 | 0.00 | 0.00 | – |
| gluecos | en | xsir | 141 | 6.32 | 0.022 [-0.043, 0.095] | 0.62 | 0.000 [-0.016, 0.017] | 0.95 | 0.04 | 196 | 0.00 | 0.00 | – |
| gluecos | hi | kgw | 141 | 14.07 | 0.093 [0.022, 0.157] | 0.74 | -0.006 [-0.020, 0.007] | 0.94 | 0.01 | 197 | 0.84 | 0.10 | – |
| gluecos | hi | nowm | 141 | 12.73 |  | 0.74 |  | 0.96 | 0.00 | 197 | 0.86 | 0.08 | – |
| gluecos | hi | sirm | 141 | 14.96 | 0.150 [0.080, 0.212] | 0.74 | 0.000 [-0.013, 0.013] | 0.95 | 0.02 | 194 | 0.86 | 0.10 | – |
| gluecos | hi | unigram | 141 | 13.17 | 0.032 [-0.030, 0.093] | 0.72 | -0.019 [-0.035, -0.005] | 0.93 | 0.01 | 194 | 0.88 | 0.08 | – |
| gluecos | hi | xsir | 141 | 13.77 | 0.081 [0.012, 0.151] | 0.73 | -0.013 [-0.027, 0.001] | 0.95 | 0.01 | 194 | 0.85 | 0.10 | – |
| lince | cs | kgw | 112 | 9.27 | 0.214 [0.153, 0.275] | 0.57 | 0.008 [-0.011, 0.028] | 0.99 | 0.00 | 211 | 0.82 | 0.12 | – |
| lince | cs | nowm | 112 | 7.35 |  | 0.56 |  | 0.99 | 0.00 | 212 | 0.81 | 0.11 | – |
| lince | cs | sirm | 112 | 9.44 | 0.219 [0.160, 0.275] | 0.55 | -0.009 [-0.029, 0.010] | 0.98 | 0.00 | 211 | 0.83 | 0.10 | – |
| lince | cs | unigram | 112 | 8.56 | 0.145 [0.092, 0.201] | 0.56 | -0.002 [-0.021, 0.017] | 0.98 | 0.00 | 213 | 0.88 | 0.10 | – |
| lince | cs | xsir | 112 | 8.66 | 0.177 [0.125, 0.232] | 0.56 | 0.002 [-0.016, 0.022] | 0.98 | 0.00 | 212 | 0.89 | 0.08 | – |
| lince | en | kgw | 112 | 6.39 | 0.240 [0.193, 0.291] | 0.58 | -0.010 [-0.025, 0.005] | 0.98 | 0.01 | 202 | 0.00 | 0.01 | – |
| lince | en | nowm | 112 | 5.01 |  | 0.59 |  | 0.98 | 0.01 | 201 | 0.00 | 0.00 | – |
| lince | en | sirm | 112 | 5.79 | 0.109 [0.063, 0.154] | 0.58 | -0.008 [-0.025, 0.010] | 0.99 | 0.01 | 209 | 0.00 | 0.00 | – |
| lince | en | unigram | 112 | 6.09 | 0.199 [0.149, 0.250] | 0.60 | 0.011 [-0.006, 0.029] | 0.98 | 0.01 | 199 | 0.01 | 0.01 | – |
| lince | en | xsir | 112 | 5.48 | 0.120 [0.066, 0.171] | 0.58 | -0.009 [-0.022, 0.005] | 0.98 | 0.01 | 200 | 0.01 | 0.01 | – |
| lince | es | kgw | 112 | 5.56 | 0.180 [0.133, 0.228] | 0.65 | -0.025 [-0.043, -0.008] | 0.99 | 0.00 | 215 | 0.99 | 0.01 | – |
| lince | es | nowm | 112 | 4.61 |  | 0.67 |  | 0.98 | 0.02 | 214 | 0.99 | 0.01 | – |
| lince | es | sirm | 112 | 5.51 | 0.176 [0.124, 0.226] | 0.66 | -0.009 [-0.025, 0.007] | 0.98 | 0.02 | 214 | 0.99 | 0.01 | – |
| lince | es | unigram | 112 | 5.13 | 0.087 [0.033, 0.140] | 0.67 | -0.008 [-0.023, 0.006] | 0.98 | 0.02 | 213 | 0.99 | 0.01 | – |
| lince | es | xsir | 112 | 4.88 | 0.094 [0.041, 0.148] | 0.68 | 0.002 [-0.014, 0.019] | 0.98 | 0.01 | 213 | 0.99 | 0.02 | – |

## Attack faithfulness (cosine of translation to its watermarked source)

| data | translator | attack | method | n | faith | n changed | faith (changed) |
|---|---|---|---|---|---|---|---|
| flores | nllb | wm_en->es | kgw | 200 | 0.87 | 200 | 0.87 |
| flores | nllb | wm_en->es | sirm | 200 | 0.88 | 200 | 0.88 |
| flores | nllb | wm_en->es | unigram | 200 | 0.88 | 200 | 0.88 |
| flores | nllb | wm_en->es | xsir | 200 | 0.88 | 200 | 0.88 |
| flores | nllb | wm_en->hi | kgw | 200 | 0.83 | 200 | 0.83 |
| flores | nllb | wm_en->hi | sirm | 200 | 0.83 | 200 | 0.83 |
| flores | nllb | wm_en->hi | unigram | 200 | 0.83 | 200 | 0.83 |
| flores | nllb | wm_en->hi | xsir | 200 | 0.83 | 200 | 0.83 |
| flores | nllb | wm_es->en | kgw | 200 | 0.93 | 200 | 0.93 |
| flores | nllb | wm_es->en | sirm | 200 | 0.93 | 200 | 0.93 |
| flores | nllb | wm_es->en | unigram | 200 | 0.93 | 200 | 0.93 |
| flores | nllb | wm_es->en | xsir | 200 | 0.92 | 200 | 0.92 |
| flores | nllb | wm_hi->en | kgw | 200 | 0.89 | 200 | 0.89 |
| flores | nllb | wm_hi->en | sirm | 200 | 0.88 | 200 | 0.88 |
| flores | nllb | wm_hi->en | unigram | 200 | 0.88 | 200 | 0.88 |
| flores | nllb | wm_hi->en | xsir | 200 | 0.88 | 200 | 0.88 |
| flores | qwen | wm_en->es | kgw | 200 | 0.87 | 200 | 0.87 |
| flores | qwen | wm_en->es | sirm | 200 | 0.87 | 200 | 0.87 |
| flores | qwen | wm_en->es | unigram | 200 | 0.87 | 200 | 0.87 |
| flores | qwen | wm_en->es | xsir | 200 | 0.87 | 200 | 0.87 |
| flores | qwen | wm_en->hi | kgw | 200 | 0.79 | 200 | 0.79 |
| flores | qwen | wm_en->hi | sirm | 200 | 0.79 | 200 | 0.79 |
| flores | qwen | wm_en->hi | unigram | 200 | 0.77 | 200 | 0.77 |
| flores | qwen | wm_en->hi | xsir | 200 | 0.78 | 200 | 0.78 |
| flores | qwen | wm_es->en | kgw | 200 | 0.92 | 200 | 0.92 |
| flores | qwen | wm_es->en | sirm | 200 | 0.93 | 200 | 0.93 |
| flores | qwen | wm_es->en | unigram | 200 | 0.93 | 200 | 0.93 |
| flores | qwen | wm_es->en | xsir | 200 | 0.92 | 200 | 0.92 |
| flores | qwen | wm_hi->en | kgw | 200 | 0.86 | 200 | 0.86 |
| flores | qwen | wm_hi->en | sirm | 200 | 0.86 | 200 | 0.86 |
| flores | qwen | wm_hi->en | unigram | 200 | 0.86 | 200 | 0.86 |
| flores | qwen | wm_hi->en | xsir | 200 | 0.86 | 200 | 0.86 |
| gluecos | aya | wm_en->hi | kgw | 141 | 0.47 | 141 | 0.47 |
| gluecos | aya | wm_en->hi | sirm | 141 | 0.50 | 139 | 0.49 |
| gluecos | aya | wm_en->hi | unigram | 141 | 0.48 | 140 | 0.48 |
| gluecos | aya | wm_en->hi | xsir | 141 | 0.50 | 141 | 0.50 |
| gluecos | aya | wm_hi->en | kgw | 141 | 0.55 | 136 | 0.54 |
| gluecos | aya | wm_hi->en | sirm | 141 | 0.53 | 137 | 0.52 |
| gluecos | aya | wm_hi->en | unigram | 141 | 0.55 | 139 | 0.54 |
| gluecos | aya | wm_hi->en | xsir | 141 | 0.55 | 138 | 0.54 |
| gluecos | qwen | wm_en->hi | kgw | 141 | 0.57 | 118 | 0.51 |
| gluecos | qwen | wm_en->hi | sirm | 141 | 0.59 | 120 | 0.53 |
| gluecos | qwen | wm_en->hi | unigram | 141 | 0.56 | 113 | 0.48 |
| gluecos | qwen | wm_en->hi | xsir | 141 | 0.59 | 119 | 0.53 |
| gluecos | qwen | wm_hi->en | kgw | 141 | 0.58 | 135 | 0.57 |
| gluecos | qwen | wm_hi->en | sirm | 141 | 0.56 | 134 | 0.55 |
| gluecos | qwen | wm_hi->en | unigram | 141 | 0.57 | 136 | 0.55 |
| gluecos | qwen | wm_hi->en | xsir | 141 | 0.57 | 135 | 0.56 |
| gluecos | qwen-third | wm_en->de | kgw | 141 | 0.83 | 141 | 0.83 |
| gluecos | qwen-third | wm_en->de | sirm | 141 | 0.86 | 141 | 0.86 |
| gluecos | qwen-third | wm_en->de | unigram | 141 | 0.85 | 141 | 0.85 |
| gluecos | qwen-third | wm_en->de | xsir | 141 | 0.86 | 140 | 0.86 |
| gluecos | qwen-third | wm_en->tr | kgw | 141 | 0.80 | 141 | 0.80 |
| gluecos | qwen-third | wm_en->tr | sirm | 141 | 0.82 | 141 | 0.82 |
| gluecos | qwen-third | wm_en->tr | unigram | 141 | 0.81 | 140 | 0.81 |
| gluecos | qwen-third | wm_en->tr | xsir | 141 | 0.81 | 139 | 0.82 |
| gluecos | qwen-third | wm_en->zh | kgw | 141 | 0.79 | 140 | 0.79 |
| gluecos | qwen-third | wm_en->zh | sirm | 141 | 0.80 | 140 | 0.80 |
| gluecos | qwen-third | wm_en->zh | unigram | 141 | 0.80 | 140 | 0.80 |
| gluecos | qwen-third | wm_en->zh | xsir | 141 | 0.80 | 141 | 0.80 |
| gluecos | qwen-third | wm_hi->de | kgw | 141 | 0.59 | 140 | 0.59 |
| gluecos | qwen-third | wm_hi->de | sirm | 141 | 0.57 | 140 | 0.57 |
| gluecos | qwen-third | wm_hi->de | unigram | 141 | 0.58 | 140 | 0.58 |
| gluecos | qwen-third | wm_hi->de | xsir | 141 | 0.59 | 140 | 0.59 |
| gluecos | qwen-third | wm_hi->tr | kgw | 141 | 0.61 | 139 | 0.61 |
| gluecos | qwen-third | wm_hi->tr | sirm | 141 | 0.58 | 141 | 0.58 |
| gluecos | qwen-third | wm_hi->tr | unigram | 141 | 0.59 | 140 | 0.58 |
| gluecos | qwen-third | wm_hi->tr | xsir | 141 | 0.59 | 141 | 0.59 |
| gluecos | qwen-third | wm_hi->zh | kgw | 141 | 0.55 | 138 | 0.54 |
| gluecos | qwen-third | wm_hi->zh | sirm | 141 | 0.53 | 141 | 0.53 |
| gluecos | qwen-third | wm_hi->zh | unigram | 141 | 0.53 | 140 | 0.52 |
| gluecos | qwen-third | wm_hi->zh | xsir | 141 | 0.53 | 140 | 0.52 |
| lince | aya | wm_cs->en | kgw | 112 | 0.87 | 106 | 0.87 |
| lince | aya | wm_cs->en | sirm | 112 | 0.89 | 106 | 0.89 |
| lince | aya | wm_cs->en | unigram | 112 | 0.89 | 110 | 0.90 |
| lince | aya | wm_cs->en | xsir | 112 | 0.89 | 109 | 0.89 |
| lince | aya | wm_cs->es | kgw | 112 | 0.88 | 45 | 0.80 |
| lince | aya | wm_cs->es | sirm | 112 | 0.90 | 46 | 0.83 |
| lince | aya | wm_cs->es | unigram | 112 | 0.91 | 38 | 0.81 |
| lince | aya | wm_cs->es | xsir | 112 | 0.90 | 38 | 0.85 |
| lince | qwen | wm_cs->en | kgw | 112 | 0.86 | 103 | 0.86 |
| lince | qwen | wm_cs->en | sirm | 112 | 0.88 | 105 | 0.88 |
| lince | qwen | wm_cs->en | unigram | 112 | 0.90 | 106 | 0.90 |
| lince | qwen | wm_cs->en | xsir | 112 | 0.88 | 108 | 0.88 |
| lince | qwen | wm_cs->es | kgw | 112 | 0.88 | 25 | 0.66 |
| lince | qwen | wm_cs->es | sirm | 112 | 0.91 | 27 | 0.76 |
| lince | qwen | wm_cs->es | unigram | 112 | 0.92 | 22 | 0.77 |
| lince | qwen | wm_cs->es | xsir | 112 | 0.90 | 19 | 0.73 |
| lince | qwen-third | wm_cs->de | kgw | 112 | 0.87 | 111 | 0.87 |
| lince | qwen-third | wm_cs->de | sirm | 112 | 0.87 | 110 | 0.87 |
| lince | qwen-third | wm_cs->de | unigram | 112 | 0.88 | 112 | 0.88 |
| lince | qwen-third | wm_cs->de | xsir | 112 | 0.88 | 112 | 0.88 |
| lince | qwen-third | wm_cs->tr | kgw | 112 | 0.82 | 110 | 0.83 |
| lince | qwen-third | wm_cs->tr | sirm | 112 | 0.83 | 111 | 0.83 |
| lince | qwen-third | wm_cs->tr | unigram | 112 | 0.84 | 111 | 0.84 |
| lince | qwen-third | wm_cs->tr | xsir | 112 | 0.84 | 112 | 0.84 |
| lince | qwen-third | wm_cs->zh | kgw | 112 | 0.82 | 112 | 0.82 |
| lince | qwen-third | wm_cs->zh | sirm | 112 | 0.82 | 112 | 0.82 |
| lince | qwen-third | wm_cs->zh | unigram | 112 | 0.83 | 112 | 0.83 |
| lince | qwen-third | wm_cs->zh | xsir | 112 | 0.83 | 112 | 0.83 |
