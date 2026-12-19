from unittest import TestCase
from audit70 import compare

class Audit70(TestCase):
    def setUp(self):
        self.row=dict(moves=[['FOLD',0],['CHECK',0],['BET',12]],matrix=[[0,0,0],[4,1,-2],[5,2,-3]],
                      seed=1,samples=100,left=3)
        self.ref=dict(prior=[['FOLD',0,0],['CHECK',0,3],['BET',6,1]],session='fixture',street='turn',frame=2)
        self.data=dict(actions=[dict(action=k,target=n,chip_ev=v[1]-i,squid_delta=i,
            standard_error=0.,expected_direct_calls=0.) for i,((k,n),v) in enumerate(zip(self.row['moves'],self.row['matrix']))])

    def test_comparable_menu_and_witness(self):
        out=compare(self.row,self.ref,self.data)
        self.assertEqual(out['neutral_common_top'],('CHECK',0))
        self.assertEqual(out['neutral_top'],('BET',12))
        self.assertEqual(out['witness'],[4])
        self.assertEqual(out['only68'],[('BET',6)])

    def test_inconsistent_squid(self):
        self.data['actions'][1]['squid_delta']+=1
        with self.assertRaises(AssertionError):compare(self.row,self.ref,self.data)

    def test_no_common_worst_column(self):
        self.row['matrix'][2]=[-1,2,1]
        with self.assertRaises(AssertionError):compare(self.row,self.ref,self.data)
