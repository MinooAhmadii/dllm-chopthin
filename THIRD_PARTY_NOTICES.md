# Third-party code

## Self-Rewarding SMC

Source: <https://github.com/Algolzw/self-rewarding-smc>, directory `llada/`, commit
`553e76f26a3c9bf541074cbc1ac814aa7fedb5f7`. License: MIT (text below).

Byte-identical to that commit:

- `src/dllm_chopthin/generate.py`
- `src/dllm_chopthin/generate_smc.py`
- `src/dllm_chopthin/sanitize.py`
- `src/dllm_chopthin/postprocess_code.py`
- `src/dllm_chopthin/model/__init__.py`
- `src/dllm_chopthin/model/configuration_llada.py`
- `src/dllm_chopthin/model/modeling_llada.py`

Modified from that commit:

- `src/dllm_chopthin/eval_llada.py`

Every file in this list except `generate_smc.py` also carries an NVIDIA Apache-2.0
header, which is kept as it is.

```
MIT License

Copyright (c) 2026 balabala

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
