# Generation quality, 7B (oracle meta-llama/Llama-3.1-8B)

Paired differences are watermarked minus unwatermarked on the same prompt and seed; [95% bootstrap CI].

| data | lang | method | n | median PPL | Δ log PPL [CI] | rel | Δ rel [CI] | distinct-2 | loops | tokens | share | switch | in target |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| flores | en | kgw | 200 | 4.25 | 0.170 [0.149, 0.190] | 0.70 | -0.007 [-0.018, 0.004] | 0.96 | 0.01 | 219 | – | – | 0.99 |
| flores | en | nowm | 200 | 3.55 |  | 0.71 |  | 0.96 | 0.01 | 220 | – | – | 1.00 |
| flores | en | sirm | 200 | 4.00 | 0.124 [0.101, 0.146] | 0.70 | -0.008 [-0.020, 0.003] | 0.95 | 0.03 | 219 | – | – | 1.00 |
| flores | en | unigram | 200 | 4.09 | 0.152 [0.130, 0.174] | 0.71 | 0.003 [-0.009, 0.014] | 0.95 | 0.04 | 219 | – | – | 0.99 |
| flores | en | xsir | 200 | 3.91 | 0.111 [0.085, 0.135] | 0.71 | 0.001 [-0.010, 0.013] | 0.95 | 0.06 | 220 | – | – | 1.00 |
| flores | es | kgw | 200 | 4.01 | 0.188 [0.159, 0.218] | 0.76 | -0.038 [-0.051, -0.024] | 0.95 | 0.01 | 220 | – | – | 1.00 |
| flores | es | nowm | 200 | 3.28 |  | 0.80 |  | 0.95 | 0.01 | 220 | – | – | 1.00 |
| flores | es | sirm | 200 | 3.86 | 0.144 [0.115, 0.174] | 0.77 | -0.026 [-0.041, -0.011] | 0.95 | 0.01 | 220 | – | – | 1.00 |
| flores | es | unigram | 200 | 3.80 | 0.143 [0.116, 0.172] | 0.78 | -0.017 [-0.028, -0.005] | 0.94 | 0.01 | 219 | – | – | 0.99 |
| flores | es | xsir | 200 | 3.60 | 0.110 [0.080, 0.139] | 0.77 | -0.022 [-0.035, -0.009] | 0.95 | 0.02 | 220 | – | – | 1.00 |
| flores | hi | kgw | 200 | 5.54 | 0.363 [0.306, 0.418] | 0.65 | -0.056 [-0.079, -0.031] | 0.04 | 0.00 | 220 | – | – | 1.00 |
| flores | hi | nowm | 200 | 3.85 |  | 0.71 |  | 0.03 | 0.00 | 220 | – | – | 1.00 |
| flores | hi | sirm | 200 | 5.04 | 0.264 [0.198, 0.327] | 0.64 | -0.066 [-0.089, -0.043] | 0.05 | 0.00 | 220 | – | – | 1.00 |
| flores | hi | unigram | 200 | 5.87 | 0.433 [0.367, 0.498] | 0.61 | -0.096 [-0.121, -0.072] | 0.04 | 0.00 | 220 | – | – | 1.00 |
| flores | hi | xsir | 200 | 4.67 | 0.207 [0.151, 0.262] | 0.67 | -0.043 [-0.064, -0.020] | 0.06 | 0.00 | 220 | – | – | 1.00 |
| gluecos | en | kgw | 141 | 6.02 | 0.114 [0.073, 0.156] | 0.66 | 0.007 [-0.007, 0.022] | 0.96 | 0.01 | 205 | 0.00 | 0.00 | – |
| gluecos | en | nowm | 141 | 5.27 |  | 0.65 |  | 0.96 | 0.02 | 202 | 0.00 | 0.00 | – |
| gluecos | en | sirm | 141 | 5.39 | 0.021 [-0.021, 0.062] | 0.64 | -0.006 [-0.022, 0.009] | 0.95 | 0.01 | 205 | 0.00 | 0.00 | – |
| gluecos | en | unigram | 141 | 5.61 | 0.066 [0.018, 0.111] | 0.64 | -0.007 [-0.020, 0.007] | 0.96 | 0.01 | 206 | 0.00 | 0.00 | – |
| gluecos | en | xsir | 141 | 5.78 | 0.094 [0.050, 0.137] | 0.64 | -0.010 [-0.025, 0.006] | 0.96 | 0.01 | 207 | 0.00 | 0.00 | – |
| gluecos | hi | kgw | 141 | 15.16 | 0.047 [-0.046, 0.136] | 0.74 | -0.008 [-0.025, 0.010] | 0.93 | 0.04 | 202 | 0.80 | 0.13 | – |
| gluecos | hi | nowm | 141 | 13.43 |  | 0.74 |  | 0.95 | 0.01 | 200 | 0.82 | 0.11 | – |
| gluecos | hi | sirm | 141 | 14.30 | 0.052 [-0.043, 0.149] | 0.74 | -0.008 [-0.024, 0.010] | 0.93 | 0.05 | 205 | 0.77 | 0.15 | – |
| gluecos | hi | unigram | 141 | 13.58 | -0.039 [-0.129, 0.056] | 0.72 | -0.022 [-0.039, -0.006] | 0.92 | 0.03 | 204 | 0.82 | 0.10 | – |
| gluecos | hi | xsir | 141 | 14.35 | -0.015 [-0.128, 0.094] | 0.73 | -0.016 [-0.031, 0.002] | 0.91 | 0.06 | 205 | 0.83 | 0.12 | – |
| lince | cs | kgw | 112 | 8.23 | 0.274 [0.207, 0.339] | 0.62 | -0.026 [-0.048, -0.004] | 0.98 | 0.02 | 216 | 0.89 | 0.07 | – |
| lince | cs | nowm | 112 | 6.19 |  | 0.65 |  | 0.98 | 0.00 | 214 | 0.87 | 0.07 | – |
| lince | cs | sirm | 112 | 7.56 | 0.190 [0.121, 0.258] | 0.61 | -0.035 [-0.057, -0.015] | 0.97 | 0.03 | 218 | 0.87 | 0.06 | – |
| lince | cs | unigram | 112 | 7.67 | 0.244 [0.183, 0.304] | 0.62 | -0.033 [-0.053, -0.013] | 0.97 | 0.01 | 216 | 0.90 | 0.06 | – |
| lince | cs | xsir | 112 | 7.79 | 0.235 [0.165, 0.304] | 0.62 | -0.026 [-0.050, -0.002] | 0.97 | 0.00 | 217 | 0.89 | 0.05 | – |
| lince | en | kgw | 112 | 5.85 | 0.154 [0.108, 0.198] | 0.59 | 0.000 [-0.016, 0.018] | 0.98 | 0.03 | 209 | 0.01 | 0.01 | – |
| lince | en | nowm | 112 | 4.96 |  | 0.59 |  | 0.98 | 0.01 | 208 | 0.01 | 0.01 | – |
| lince | en | sirm | 112 | 5.65 | 0.156 [0.109, 0.206] | 0.57 | -0.022 [-0.039, -0.005] | 0.97 | 0.00 | 214 | 0.01 | 0.01 | – |
| lince | en | unigram | 112 | 5.83 | 0.119 [0.068, 0.171] | 0.57 | -0.022 [-0.040, -0.006] | 0.98 | 0.01 | 209 | 0.01 | 0.01 | – |
| lince | en | xsir | 112 | 5.61 | 0.121 [0.081, 0.164] | 0.58 | -0.013 [-0.031, 0.006] | 0.97 | 0.03 | 208 | 0.00 | 0.01 | – |
| lince | es | kgw | 112 | 5.90 | 0.235 [0.186, 0.286] | 0.63 | -0.011 [-0.025, 0.005] | 0.97 | 0.01 | 218 | 0.99 | 0.02 | – |
| lince | es | nowm | 112 | 4.72 |  | 0.64 |  | 0.98 | 0.01 | 217 | 0.99 | 0.02 | – |
| lince | es | sirm | 112 | 5.91 | 0.235 [0.181, 0.287] | 0.64 | -0.009 [-0.025, 0.009] | 0.98 | 0.01 | 218 | 0.98 | 0.02 | – |
| lince | es | unigram | 112 | 5.56 | 0.196 [0.141, 0.256] | 0.62 | -0.019 [-0.035, -0.005] | 0.97 | 0.00 | 217 | 0.98 | 0.02 | – |
| lince | es | xsir | 112 | 5.60 | 0.173 [0.124, 0.221] | 0.64 | -0.003 [-0.020, 0.014] | 0.98 | 0.02 | 218 | 0.99 | 0.02 | – |

## Attack faithfulness (cosine of translation to its watermarked source)

| data | translator | attack | method | n | faith | n changed | faith (changed) |
|---|---|---|---|---|---|---|---|
| flores | nllb | wm_en->es | kgw | 200 | 0.88 | 200 | 0.88 |
| flores | nllb | wm_en->es | sirm | 200 | 0.88 | 200 | 0.88 |
| flores | nllb | wm_en->es | unigram | 200 | 0.87 | 200 | 0.87 |
| flores | nllb | wm_en->es | xsir | 200 | 0.87 | 200 | 0.87 |
| flores | nllb | wm_en->hi | kgw | 200 | 0.83 | 200 | 0.83 |
| flores | nllb | wm_en->hi | sirm | 200 | 0.83 | 200 | 0.83 |
| flores | nllb | wm_en->hi | unigram | 200 | 0.83 | 200 | 0.83 |
| flores | nllb | wm_en->hi | xsir | 200 | 0.83 | 200 | 0.83 |
| flores | nllb | wm_es->en | kgw | 200 | 0.93 | 199 | 0.92 |
| flores | nllb | wm_es->en | sirm | 200 | 0.93 | 200 | 0.93 |
| flores | nllb | wm_es->en | unigram | 200 | 0.93 | 200 | 0.93 |
| flores | nllb | wm_es->en | xsir | 200 | 0.93 | 200 | 0.93 |
| flores | nllb | wm_hi->en | kgw | 200 | 0.86 | 199 | 0.86 |
| flores | nllb | wm_hi->en | sirm | 200 | 0.85 | 200 | 0.85 |
| flores | nllb | wm_hi->en | unigram | 200 | 0.86 | 200 | 0.86 |
| flores | nllb | wm_hi->en | xsir | 200 | 0.86 | 200 | 0.86 |
| flores | qwen | wm_en->es | kgw | 200 | 0.86 | 200 | 0.86 |
| flores | qwen | wm_en->es | sirm | 200 | 0.86 | 200 | 0.86 |
| flores | qwen | wm_en->es | unigram | 200 | 0.87 | 200 | 0.87 |
| flores | qwen | wm_en->es | xsir | 200 | 0.86 | 200 | 0.86 |
| flores | qwen | wm_en->hi | kgw | 200 | 0.73 | 199 | 0.73 |
| flores | qwen | wm_en->hi | sirm | 200 | 0.74 | 200 | 0.74 |
| flores | qwen | wm_en->hi | unigram | 200 | 0.75 | 200 | 0.75 |
| flores | qwen | wm_en->hi | xsir | 200 | 0.74 | 199 | 0.74 |
| flores | qwen | wm_es->en | kgw | 200 | 0.92 | 200 | 0.92 |
| flores | qwen | wm_es->en | sirm | 200 | 0.92 | 200 | 0.92 |
| flores | qwen | wm_es->en | unigram | 200 | 0.93 | 199 | 0.93 |
| flores | qwen | wm_es->en | xsir | 200 | 0.92 | 200 | 0.92 |
| flores | qwen | wm_hi->en | kgw | 200 | 0.83 | 199 | 0.83 |
| flores | qwen | wm_hi->en | sirm | 200 | 0.83 | 200 | 0.83 |
| flores | qwen | wm_hi->en | unigram | 200 | 0.83 | 200 | 0.83 |
| flores | qwen | wm_hi->en | xsir | 200 | 0.84 | 200 | 0.84 |
| gluecos | aya | wm_en->hi | kgw | 141 | 0.48 | 141 | 0.48 |
| gluecos | aya | wm_en->hi | sirm | 141 | 0.48 | 141 | 0.48 |
| gluecos | aya | wm_en->hi | unigram | 141 | 0.47 | 141 | 0.47 |
| gluecos | aya | wm_en->hi | xsir | 141 | 0.49 | 141 | 0.49 |
| gluecos | aya | wm_hi->en | kgw | 141 | 0.57 | 137 | 0.56 |
| gluecos | aya | wm_hi->en | sirm | 141 | 0.59 | 128 | 0.57 |
| gluecos | aya | wm_hi->en | unigram | 141 | 0.57 | 133 | 0.55 |
| gluecos | aya | wm_hi->en | xsir | 141 | 0.59 | 132 | 0.57 |
| gluecos | qwen | wm_en->hi | kgw | 141 | 0.79 | 65 | 0.60 |
| gluecos | qwen | wm_en->hi | sirm | 141 | 0.75 | 69 | 0.54 |
| gluecos | qwen | wm_en->hi | unigram | 141 | 0.80 | 57 | 0.56 |
| gluecos | qwen | wm_en->hi | xsir | 141 | 0.80 | 61 | 0.57 |
| gluecos | qwen | wm_hi->en | kgw | 141 | 0.63 | 123 | 0.59 |
| gluecos | qwen | wm_hi->en | sirm | 141 | 0.65 | 116 | 0.60 |
| gluecos | qwen | wm_hi->en | unigram | 141 | 0.63 | 129 | 0.61 |
| gluecos | qwen | wm_hi->en | xsir | 141 | 0.65 | 117 | 0.60 |
| gluecos | qwen-third | wm_en->de | kgw | 141 | 0.87 | 141 | 0.87 |
| gluecos | qwen-third | wm_en->de | sirm | 141 | 0.88 | 140 | 0.88 |
| gluecos | qwen-third | wm_en->de | unigram | 141 | 0.88 | 141 | 0.88 |
| gluecos | qwen-third | wm_en->de | xsir | 141 | 0.86 | 141 | 0.86 |
| gluecos | qwen-third | wm_en->tr | kgw | 141 | 0.83 | 141 | 0.83 |
| gluecos | qwen-third | wm_en->tr | sirm | 141 | 0.84 | 140 | 0.84 |
| gluecos | qwen-third | wm_en->tr | unigram | 141 | 0.84 | 139 | 0.84 |
| gluecos | qwen-third | wm_en->tr | xsir | 141 | 0.82 | 140 | 0.83 |
| gluecos | qwen-third | wm_en->zh | kgw | 141 | 0.83 | 141 | 0.83 |
| gluecos | qwen-third | wm_en->zh | sirm | 141 | 0.85 | 140 | 0.85 |
| gluecos | qwen-third | wm_en->zh | unigram | 141 | 0.84 | 141 | 0.84 |
| gluecos | qwen-third | wm_en->zh | xsir | 141 | 0.84 | 141 | 0.84 |
| gluecos | qwen-third | wm_hi->de | kgw | 141 | 0.61 | 134 | 0.59 |
| gluecos | qwen-third | wm_hi->de | sirm | 141 | 0.62 | 139 | 0.62 |
| gluecos | qwen-third | wm_hi->de | unigram | 141 | 0.63 | 136 | 0.62 |
| gluecos | qwen-third | wm_hi->de | xsir | 141 | 0.65 | 130 | 0.62 |
| gluecos | qwen-third | wm_hi->tr | kgw | 141 | 0.65 | 129 | 0.62 |
| gluecos | qwen-third | wm_hi->tr | sirm | 141 | 0.63 | 133 | 0.62 |
| gluecos | qwen-third | wm_hi->tr | unigram | 141 | 0.65 | 134 | 0.63 |
| gluecos | qwen-third | wm_hi->tr | xsir | 141 | 0.66 | 125 | 0.62 |
| gluecos | qwen-third | wm_hi->zh | kgw | 141 | 0.54 | 140 | 0.54 |
| gluecos | qwen-third | wm_hi->zh | sirm | 141 | 0.57 | 138 | 0.57 |
| gluecos | qwen-third | wm_hi->zh | unigram | 141 | 0.57 | 137 | 0.56 |
| gluecos | qwen-third | wm_hi->zh | xsir | 141 | 0.56 | 141 | 0.56 |
| lince | aya | wm_cs->en | kgw | 112 | 0.89 | 106 | 0.89 |
| lince | aya | wm_cs->en | sirm | 112 | 0.90 | 105 | 0.91 |
| lince | aya | wm_cs->en | unigram | 112 | 0.91 | 107 | 0.91 |
| lince | aya | wm_cs->en | xsir | 112 | 0.90 | 107 | 0.90 |
| lince | aya | wm_cs->es | kgw | 112 | 0.93 | 34 | 0.87 |
| lince | aya | wm_cs->es | sirm | 112 | 0.93 | 38 | 0.89 |
| lince | aya | wm_cs->es | unigram | 112 | 0.93 | 42 | 0.89 |
| lince | aya | wm_cs->es | xsir | 112 | 0.94 | 31 | 0.89 |
| lince | qwen | wm_cs->en | kgw | 112 | 0.91 | 95 | 0.91 |
| lince | qwen | wm_cs->en | sirm | 112 | 0.92 | 96 | 0.92 |
| lince | qwen | wm_cs->en | unigram | 112 | 0.93 | 91 | 0.92 |
| lince | qwen | wm_cs->en | xsir | 112 | 0.93 | 96 | 0.92 |
| lince | qwen | wm_cs->es | kgw | 112 | 0.95 | 15 | 0.80 |
| lince | qwen | wm_cs->es | sirm | 112 | 0.97 | 14 | 0.84 |
| lince | qwen | wm_cs->es | unigram | 112 | 0.96 | 15 | 0.80 |
| lince | qwen | wm_cs->es | xsir | 112 | 0.97 | 12 | 0.86 |
| lince | qwen-third | wm_cs->de | kgw | 112 | 0.90 | 111 | 0.90 |
| lince | qwen-third | wm_cs->de | sirm | 112 | 0.90 | 111 | 0.91 |
| lince | qwen-third | wm_cs->de | unigram | 112 | 0.89 | 111 | 0.89 |
| lince | qwen-third | wm_cs->de | xsir | 112 | 0.91 | 111 | 0.91 |
| lince | qwen-third | wm_cs->tr | kgw | 112 | 0.84 | 111 | 0.84 |
| lince | qwen-third | wm_cs->tr | sirm | 112 | 0.87 | 109 | 0.87 |
| lince | qwen-third | wm_cs->tr | unigram | 112 | 0.85 | 110 | 0.85 |
| lince | qwen-third | wm_cs->tr | xsir | 112 | 0.86 | 110 | 0.86 |
| lince | qwen-third | wm_cs->zh | kgw | 112 | 0.86 | 112 | 0.86 |
| lince | qwen-third | wm_cs->zh | sirm | 112 | 0.86 | 112 | 0.86 |
| lince | qwen-third | wm_cs->zh | unigram | 112 | 0.86 | 112 | 0.86 |
| lince | qwen-third | wm_cs->zh | xsir | 112 | 0.86 | 112 | 0.86 |
