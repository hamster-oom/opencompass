"""Regression tests for the opt-in C-Eval option-aware configuration."""

import unittest
from pathlib import Path

from mmengine.config import Config

from opencompass.utils.text_postprocessors import (first_capital_postprocess,
                                                   first_option_postprocess)


class TestCEvalOptionConfig(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[2]
        config_dir = root / 'opencompass/configs/datasets/ceval'
        cls.default = Config.fromfile(config_dir / 'ceval_gen.py').ceval_datasets
        cls.alternative = Config.fromfile(
            config_dir / 'ceval_gen_option.py').ceval_datasets

    def test_same_subjects_and_splits(self):
        self.assertEqual(len(self.default), 52)
        self.assertEqual(len(self.alternative), len(self.default))
        for original, alternative in zip(self.default, self.alternative):
            self.assertEqual(original.abbr, alternative.abbr)
            self.assertEqual(original.path, alternative.path)
            self.assertEqual(original.reader_cfg, alternative.reader_cfg)
            self.assertEqual(original.infer_cfg.retriever.fix_id_list,
                             alternative.infer_cfg.retriever.fix_id_list)

    @staticmethod
    def _processor_name(processor):
        return processor.rsplit('.', 1)[-1] if isinstance(processor, str) else processor.__name__

    def test_default_and_alternative_processors(self):
        for original, alternative in zip(self.default, self.alternative):
            original_processor = original.eval_cfg.pred_postprocessor
            alternative_processor = alternative.eval_cfg.pred_postprocessor
            self.assertEqual(self._processor_name(original_processor.type), 'first_capital_postprocess')
            self.assertEqual(self._processor_name(alternative_processor.type), 'first_option_postprocess')
            self.assertEqual(alternative_processor.options, 'ABCD')
            self.assertFalse(alternative_processor.cushion)

    def test_option_aware_extraction(self):
        processor = self.alternative[0].eval_cfg.pred_postprocessor
        kwargs = {k: v for k, v in processor.items() if k != 'type'}
        fn = processor.type
        if isinstance(fn, str):
            self.assertEqual(self._processor_name(fn), 'first_option_postprocess')
            fn = first_option_postprocess
        cases = [
            ('CPU 是中央处理器，因此答案是 B。', 'C', 'B'),
            ('Based on the explanation, the answer is D.', 'B', 'D'),
            ('排除 A 和 B，答案是 C。', 'A', 'C'),
            ('A', 'A', 'A'),
            ('B.', 'B', 'B'),
            ('CPU', 'C', ''),
            ('没有给出答案', '', ''),
        ]
        for response, old, new in cases:
            with self.subTest(response=response):
                self.assertEqual(first_capital_postprocess(response), old)
                self.assertEqual(fn(response, **kwargs), new)


if __name__ == '__main__':
    unittest.main()
