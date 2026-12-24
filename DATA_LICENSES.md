# Data Sources and Licenses

This notice concerns the semantic knowledge base distributed with this project. It does not replace the licenses of the source data, models, or software.

## MS COCO captions

The semantic knowledge base is derived from MS COCO captions provided by the COCO Consortium under the [Creative Commons Attribution 4.0 International license (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

- Source: [MS COCO](https://cocodataset.org/).
- Terms: [COCO Terms of Use](https://cocodataset.org/dataset/termsofuse.htm).
- Split: Karpathy training split, including `train` and `restval` from `dataset_coco.json`.
- Changes: captions are processed into objects, attributes, and relational triplets using FACTUAL (`lizhuang144/flan-t5-base-VG-factual-sg-id`); attribute and triplet phrases are produced using SimpleNLG. The metadata retains the original captions and image identifiers.

Redistribution of COCO-derived content must comply with CC BY 4.0, including attribution, a license link, disclosure of modifications, retention of applicable notices, and no implication of endorsement.

COCO images have separate terms and are not included in this download.

## Retrieval index

`kb_i2t_index.faiss` contains caption embeddings generated with [`apple/DFN5B-CLIP-ViT-H-14`](https://huggingface.co/apple/DFN5B-CLIP-ViT-H-14).

For distribution purposes, this project treats the retrieval index as a Model Derivative and applies the conditions of the [Apple Machine Learning Research Model License Agreement](licenses/APPLE_DFN5B_LICENSE.txt). This is the project's distribution approach, not an assertion that Apple explicitly classifies inference embeddings as Model Derivatives.

**The retrieval index is provided exclusively for non-commercial scientific research and academic development. Commercial exploitation, product development, and use in commercial products or services are excluded.** This restriction concerns the retrieval index and does not replace the CC BY 4.0 terms applicable to the COCO captions.

> Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement.

The index was created by encoding COCO training captions, L2-normalizing the resulting vectors, and storing them in a FAISS index. The Apple model's architecture and weights were not modified or fine-tuned. The index is not an Apple model checkpoint, and Apple does not endorse this resource.

Retain this notice and include the full [Apple license](licenses/APPLE_DFN5B_LICENSE.txt) when redistributing the index. The [upstream license](https://huggingface.co/apple/DFN5B-CLIP-ViT-H-14/blob/main/LICENSE) remains authoritative; this notice does not grant rights beyond the applicable licenses.

## Processing tools

The metadata was created using [FACTUAL](https://github.com/zhuang-li/FactualSceneGraph) and [SimpleNLG for Python](https://pypi.org/project/simplenlg/). Their software and model terms remain separate from the COCO caption license; using these tools does not make their software licenses the license of the entire knowledge base.

Please retain this notice with copies of the distributed knowledge base. In publications, acknowledge the source dataset, split, and models used.
