import unittest
from unittest.mock import patch
import joint68


class JointAudit(unittest.TestCase):
    def setUp(self):
        self.branch=dict(group_weight=.25, personal_weight=.25, group_hands=23,
                         personal_hands=12, group=dict(opportunities=23),
                         personal=dict(opportunities=12), identity_confirmed=True,
                         prior_weight=.5625, net_group_weight=.1875)

    def test_sequential_not_additive(self):
        self.assertEqual(joint68.weights(self.branch),[.5625,.1875,.25])
        with self.assertRaises(ValueError):
            joint68.weights(dict(self.branch,prior_weight=.5,net_group_weight=.25))

    def test_disallow_insufficient_and_unconfirmed(self):
        for change in [dict(personal=dict(opportunities=11)),dict(identity_confirmed=False)]:
            with self.assertRaises(ValueError):
                joint68.weights(dict(self.branch,**change))

    def test_actions_exact_size(self):
        a=joint68.keyed([('BET',55,3.),('BET',56,2.)])
        self.assertEqual(len(a),2)
        with self.assertRaises(ValueError):
            joint68.keyed([('BET',55,3.),('BET',55,2.)])

    def test_unexpected_retrieval_not_relabeled(self):
        with patch.object(joint68,'retrieve',return_value=dict(level='L1')):
            with self.assertRaisesRegex(ValueError,'unexpected retrieval'):
                joint68.compare({},None,None)
