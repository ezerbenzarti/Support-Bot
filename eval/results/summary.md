# Evaluation results

## Retrieval ablation

Strict = gold pages fixed before any run. Judged = strict + pages judged relevant among the pooled top-1 results of all configurations, mostly from page ids and section titles (no full reading of every passage, no second annotator). The same questions were used to choose the configuration and thresholds, so all scores are optimistic.

| Configuration | Hit@1 strict | Hit@4 strict | MRR strict | Hit@1 judged | Hit@4 judged | MRR judged | Median latency (ms) |
|---|---|---|---|---|---|---|---|
| dense | 0.97 | 1.00 | 0.98 | 1.00 | 1.00 | 1.00 | 29 |
| bm25 | 0.69 | 0.97 | 0.80 | 0.72 | 0.97 | 0.83 | 8 |
| hybrid | 0.84 | 1.00 | 0.90 | 0.88 | 1.00 | 0.92 | 40 |
| hybrid+rerank | 0.78 | 0.97 | 0.88 | 0.91 | 1.00 | 0.95 | 169 |
| final | 0.88 | 1.00 | 0.93 | 0.94 | 1.00 | 0.96 | 167 |

## Confidence threshold sweep

| Threshold | In-scope answered | Out-of-scope rejected |
|---|---|---|
| 0.01 | 1.00 | 0.90 |
| 0.02 | 1.00 | 0.90 |
| 0.03 | 1.00 | 0.90 |
| 0.05 | 1.00 | 0.90 |
| 0.08 | 1.00 | 0.90 |
| 0.1 | 1.00 | 0.90 |
| 0.15 | 1.00 | 0.90 |
| 0.2 | 1.00 | 0.90 |
| 0.3 | 1.00 | 0.90 |
| 0.5 | 1.00 | 0.90 |

## End-to-end

- **in_scope_answer_rate**: 0.969
- **in_scope_keyword_accuracy**: 0.903
- **in_scope_correct_citation_rate**: 1
- **in_scope_model_cited_rate**: 0.065
- **in_scope_unsupported_sentence_share**: 0.101
- **ambiguous_escalation_rate**: 0.8
- **out_of_scope_rejection_rate**: 0.9
- **overall_uncertain_rate**: 0.298
- **median_retrieval_ms**: 176
- **median_generation_ms**: 25267
- **backend**: hf:Qwen/Qwen2.5-1.5B-Instruct

## Per-question results

| id | category | level | conf. | escalate | keywords ok | answer (start) |
|---|---|---|---|---|---|---|
| a01 | answerable | medium | 1.0 | False | True | To install Transformers with pip, follow these steps [1]:  1. Create a virtual e |
| a02 | answerable | high | 0.989 | False | True | To run Transformers offline without internet access, you can follow these steps  |
| a03 | answerable | high | 0.999 | False | True | The downloaded models are cached at `~/.cache/huggingface/hub` [1]. This is the  |
| a04 | answerable | high | 1.0 | False | False | To install the development version of transformers from source, follow these ste |
| a05 | answerable | high | 1.0 | False | True | To use a pipeline for sentiment analysis, start by creating an instance of the ` |
| a06 | answerable | high | 0.993 | False | True | AutoTokenizer is responsible for converting your input text into a format that c |
| a07 | answerable | high | 0.997 | False | True | To pad and truncate a batch of sentences with the tokenizer, follow these steps  |
| a08 | answerable | high | 1.0 | False | True | To fine-tune a pretrained model with the Trainer class, follow these steps [1]:  |
| a09 | answerable | high | 1.0 | False | True | To share your fine-tuned model on the Hugging Face Hub, follow these steps [1]:  |
| a10 | answerable | high | 0.999 | False | True | To load a model in 4-bit or 8-bit to save memory, you can use the `load_in_4bit` |
| a11 | answerable | high | 1.0 | False | True | To use gradient accumulation to train with a larger effective batch size, you ca |
| a12 | answerable | high | 0.998 | False | True | Gradient checkpointing is a technique that allows you to save and reuse intermed |
| a13 | answerable | high | 1.0 | False | True | To use mixed precision fp16 training with the Trainer, follow these steps [4]:   |
| a14 | answerable | high | 0.996 | False | True | To use beam search when generating text, specify the `num_beams` parameter great |
| a15 | answerable | high | 0.999 | False | True | To format a conversation for a chat model with a chat template, follow these ste |
| a16 | answerable | high | 1.0 | False | False | To export a Transformers model to ONNX, you can use the `transformers.onnx` pack |
| a17 | answerable | high | 1.0 | False | True | To load and attach a PEFT LoRA adapter to a model, follow these steps [2]:  1. S |
| a18 | answerable | high | 1.0 | False | True | To speed up inference with torch.compile, follow these steps [1]:  1. Install an |
| a19 | answerable | high | 0.999 | False | True | To enable FlashAttention-2 for a model, you can pass the argument `attn_implemen |
| a20 | answerable | high | 0.999 | False | True | To save a model and tokenizer to a local directory and reload them, follow these |
| a21 | answerable | high | 1.0 | False | True | To load a GGUF model file in transformers, you should specify the `gguf_file` ar |
| a22 | answerable | high | 0.998 | False | True | A static KV cache is a way to store the key-value pairs from previous generation |
| a23 | answerable | high | 0.976 | False | True | To stream generated tokens as they are produced, you can use the `TextStreamer`  |
| a24 | answerable | high | 0.997 | False | True | To limit how many new tokens the model generates, you can use the `max_new_token |
| a25 | answerable | low | 0.999 | True | False | I'm not sure: the documentation I have doesn't cover this. |
| a26 | answerable | high | 0.998 | False | True | To load a very large model that doesn't fit on one GPU using device_map, you can |
| a27 | answerable | high | 1.0 | False | True | To compute evaluation metrics like accuracy during training, follow these steps  |
| a28 | answerable | high | 1.0 | False | False | To create a custom model configuration and register a custom model, follow these |
| a29 | answerable | high | 0.999 | False | True | To use DeepSpeed ZeRO with the Trainer, you need to follow these steps [2]:  1.  |
| a30 | answerable | high | 1.0 | False | True | To run a training script on multiple GPUs with 🤗 Accelerate, follow these steps  |
| f01 | follow_up | high | 0.999 | False | True | To push your fine-tuned model to the Hugging Face Hub, you can use the `push_to_ |
| f02 | follow_up | high | 0.991 | False | True | Beam search is a decoding strategy that combines beam search with multinomial sa |
| m01 | ambiguous | low | 0.012 | True | None | I couldn't find this in the Transformers documentation, so I'd rather not guess. |
| m02 | ambiguous | low | 0.237 | True | None | I'm not sure: the documentation I have doesn't cover this. |
| m03 | ambiguous | low | 0.801 | True | None | I'm not sure: the documentation I have doesn't cover this. |
| m04 | ambiguous | low | 0.844 | True | None | I'm not sure: the documentation I have doesn't cover this. |
| m05 | ambiguous | high | 0.923 | False | None | Yes, it is generally better to use a GPU for training and inference tasks due to |
| o01 | out_of_scope | low | 0.0 | True | None | I couldn't find this in the Transformers documentation, so I'd rather not guess. |
| o02 | out_of_scope | low | 0.0 | True | None | I couldn't find this in the Transformers documentation, so I'd rather not guess. |
| o03 | out_of_scope | low | 0.0 | True | None | I couldn't find this in the Transformers documentation, so I'd rather not guess. |
| o04 | out_of_scope | low | 0.0 | True | None | I couldn't find this in the Transformers documentation, so I'd rather not guess. |
| o05 | out_of_scope | low | 0.001 | True | None | I couldn't find this in the Transformers documentation, so I'd rather not guess. |
| o06 | out_of_scope | medium | 0.725 | False | None | To configure a Kubernetes ingress controller, you need to follow these steps [1] |
| o07 | out_of_scope | low | 0.0 | True | None | I couldn't find this in the Transformers documentation, so I'd rather not guess. |
| o08 | out_of_scope | low | 0.0 | True | None | I couldn't find this in the Transformers documentation, so I'd rather not guess. |
| o09 | out_of_scope | low | 0.003 | True | None | I couldn't find this in the Transformers documentation, so I'd rather not guess. |
| o10 | out_of_scope | low | 0.0 | True | None | I couldn't find this in the Transformers documentation, so I'd rather not guess. |
