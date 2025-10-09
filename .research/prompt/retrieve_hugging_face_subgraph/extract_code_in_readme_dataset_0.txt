
Input:
From the Hugging Face README provided in “# README,” extract and output only the Python code required for execution. Do not output any other information. In particular, if no implementation method is described, output an empty string.

# README
---
dataset_info:
  features:
  - name: text
    dtype: string
  splits:
  - name: train
    num_bytes: 10755392
    num_examples: 17556
  - name: validation
    num_bytes: 1128040
    num_examples: 1841
  - name: test
    num_bytes: 1268541
    num_examples: 2183
  download_size: 7554554
  dataset_size: 13151973
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
  - split: validation
    path: data/validation-*
  - split: test
    path: data/test-*
---

Output:
{
    "extracted_code": ""
}
