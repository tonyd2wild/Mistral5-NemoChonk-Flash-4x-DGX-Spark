# Model license (Mistral 5 Flash weights)

**This repository contains no model weights.** It holds patches, scripts, test harnesses and logs only.

The weights used here are [mistralai/NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview), released by Mistral under the **Mistral 5 Ecosystem Open-Weight License**, a modified MIT license. That license, not this repository's Apache-2.0 license, governs any use of the weights and of anything derived from them, including the MXFP8 trunk and `lm_head` that `scripts/start_flash.sh` builds in GPU memory at load time.

In short (the full text below is what counts): use, modification and redistribution are allowed for commercial and non-commercial purposes, with the copyright and permission notice kept. Two cases need a separate commercial license from Mistral before any use: operating a Model-as-a-Service business (giving third parties inference or post-training access to the model with meaningful control over inputs, parameters or training data), or aggregate revenue above 1 billion US dollars over any 12 consecutive months. Temporary internal testing, evaluation and benchmarking that does not expose the model to third parties is exempt from that requirement.

The license text below is copied verbatim from the model repository's `LICENSE.md` (git blob `a0e01412ef0def8fae1dc2772b80685783f19c87`, 3,010 bytes; Mistral 5 Nano ships the same file).

---

# Mistral 5 Ecosystem Open-Weight License

This license is a modified version of the MIT license.

**Attribution notice:** 2026 - Mistral

Permission is hereby granted, free of charge, to any person (the “Licensee”) obtaining a copy of this model and associated documentation files - including the model weights, parameters, configuration files, and associated documentation (the “Model”), to deal in the Model without restriction, including without limitation the rights to (a) use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Model; (b) run, deploy, further train or otherwise modify the Model and create derivative works from it; and (c) permit persons to whom the Model is furnished to do so, subject to the following conditions:

1. The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Model.

2. If (i) the Licensee or any of its affiliates operates a Model as a Service business, or (ii) the aggregate revenue of the Licensee and its affiliates exceeds 1 billion US dollars (or the equivalent in other currencies) in total over any consecutive 12 months, then the Licensee must enter into a separate commercial license with Mistral before using the Model or its derivative works for any purpose. The Licensee may contact Mistral, using this form: <https://mistral.ai/contact/>, to request a commercial license, or use the Model on Mistral’s hosted services available at <https://mistral.ai> under their own terms.

   "Model as a Service" means giving a third party access to the Model or its derivative works for inference or post-training by any means (for instance via API or hosted endpoints), in a manner that allows such third party to exercise meaningful control over the inputs, parameters, or training data. This does not include (a) end-user products with model capabilities solely embedded within specific features or harnesses, or (b) mere relaying of requests to models hosted by others.

3. The requirements set forth in Section 2 do not apply to: (a) internal use of the Model or its derivative works by the Licensee and its affiliates on a temporary basis and solely to test, evaluate or benchmark the Model or its derivative works, provided that such use does not make the Model or its derivative works available to third parties; or (b) any use of the Model accessed through Mistral’s official products.

THE MODEL AND ANY OUTPUT THEREFROM ARE PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL MISTRAL BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE MODEL OR THE USE OR OTHER DEALINGS IN THE MODEL.

For any questions regarding this license, please contact us using the form here: <https://mistral.ai/contact/>
