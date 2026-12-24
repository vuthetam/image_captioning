# Third-party software notices

This notice covers the vendored CHAIR evaluator. Dataset and model notices for the distributed knowledge base are recorded separately in [DATA_LICENSES.md](DATA_LICENSES.md).

## CHAIR evaluator

Vendored file: [third_party/opera/chair.py](third_party/opera/chair.py).

Sources:

- Python 3 adaptation: [OPERA/chair.py](https://github.com/shikiw/OPERA/blob/main/chair.py).
- Original CHAIR implementation: [LisaAnne/Hallucination/utils/chair.py](https://github.com/LisaAnne/Hallucination/blob/master/utils/chair.py).
- Embedded object synonyms: [LisaAnne/Hallucination/data/synonyms.txt](https://github.com/LisaAnne/Hallucination/blob/master/data/synonyms.txt).

The original source links and the upstream `Modified by: Maxlinn` credit are retained in the file header.

### License notices

- **OPERA:** MIT License, Copyright (c) 2023 QidongHuang. The upstream license is reproduced in [licenses/OPERA_LICENSE.txt](licenses/OPERA_LICENSE.txt). Source: [OPERA/LICENSE](https://github.com/shikiw/OPERA/blob/main/LICENSE).
- **Original CHAIR:** the [upstream README](https://github.com/LisaAnne/Hallucination/blob/master/README.md) declares the BSD 2-Clause license. No standalone license file or original copyright notice was found in the upstream sources inspected on 2026-12-24; this notice records the published declaration without inventing a copyright holder or year.

Retain the source credits and applicable license notices when redistributing this evaluator. The OPERA MIT license does not replace the applicable terms for code inherited from the original CHAIR implementation.

### Research citation

Anna Rohrbach, Lisa Anne Hendricks, Kaylee Burns, Trevor Darrell, and Kate Saenko. **Object Hallucination in Image Captioning.** EMNLP 2018. [Paper](https://doi.org/10.18653/v1/D18-1437).
