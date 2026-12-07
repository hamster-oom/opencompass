from mmengine.config import read_base

from opencompass.utils.text_postprocessors import first_option_postprocess

with read_base():
    from .ceval_gen_5f30c7 import ceval_datasets

# Opt in to option-aware extraction without changing the default protocol.
for _dataset in ceval_datasets:
    _dataset['eval_cfg']['pred_postprocessor'] = dict(
        type=first_option_postprocess, options='ABCD', cushion=False)
del _dataset
