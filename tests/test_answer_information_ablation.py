"""检查消融组的条件隔离及向量化描述符公式。"""
import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'research/scripts'))
from answer_information_ablation import (FEATURES, COMPOSITION, active_features,
    candidate_features, describe, make_condition, probability_beam, np)


class AnswerInformationTests(unittest.TestCase):
    def setUp(self):
        self.scaler=dict(features=list(FEATURES),fitted_on='train',mean=[0.]*13,scale=[1.]*13)

    def test_no_answer_conditions_ignore_target(self):
        for mode in ('context','visible'):
            self.assertEqual(make_condition('AKXXLGAA',mode,self.scaler,'K',None),
                             make_condition('AKXXLGAA',mode,self.scaler,'K',{'invalid':'unused'}))

    def test_removed_features_cannot_change_conditions(self):
        raw=describe('AKRWLGAAPG')
        for mode in ('no_mass','no_composition','no_both'):
            changed=dict(raw)
            for feature in set(FEATURES)-set(active_features(mode)):
                changed[feature]+=1000
            self.assertEqual(make_condition('AKXXLGAAPG',mode,self.scaler,'K',raw),
                             make_condition('AKXXLGAAPG',mode,self.scaler,'K',changed))
        self.assertEqual(len(COMPOSITION),7)

    def test_vectorized_descriptors_match_package(self):
        rng=np.random.default_rng(42)
        for n in (8,17,50):
            sequences=[''.join(rng.choice(list('ACDEFGHIKLMNPQRSTVWY'),size=n)) for _ in range(30)]
            expected=[[describe(s)[f] for f in FEATURES] for s in sequences]
            np.testing.assert_allclose(candidate_features(sequences),expected,atol=1e-10,rtol=1e-12)

    def test_probability_beam_preserves_backbone_and_top1(self):
        probs=np.full((2,20),.01);probs[0,0]=.81;probs[1,1]=.81
        sequences=probability_beam('AXKXAAAA',probs)
        self.assertEqual(sequences[0],'AAKCAAAA')
        self.assertEqual(len(sequences),400)
        self.assertTrue(all(s[0]=='A' and s[2]=='K' and s[4:]=='AAAA' for s in sequences))


if __name__=='__main__':
    unittest.main()
